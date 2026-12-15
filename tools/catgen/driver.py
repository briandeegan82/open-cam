"""Driver: validate a catalog, then build + render every expanded scene.

The driver never changes a builder's behaviour: argv handed to each family builder
contains only the builder's own CLI plus --out-dir (accepted by all five) — never a
--name/--film-output flag the builder's argparse would reject. A catalog entry may
carry any flag its family builder accepts; catgen appends nothing beyond --out-dir,
and the optional --samples override rides on the builder's --pixelsamples. Film EXR
paths are fixed INSIDE the builders at repo-relative out/ locations: after the
builder exits the driver moves exactly the expected film(s) into the per-scene dir,
then renders every scene .pbrt it finds with the pipeline's pbrt.

Scheduling (story 2): ``dry_run=True`` prints the full plan (builder command, pbrt
invocation, output path per scene) and writes no files; ``batch=N`` caps concurrent
pbrt render processes (catalog order preserved, queued when saturated, sequential
at batch<=1); ``timeout=`` seconds kills a runaway subprocess and records the reason;
a ``<out-root>/.catgen/state.json`` resume file records per-scene state/duration/
failure reason so a re-run replays only the failed scenes (``resume=False`` to ignore
it for a full re-render).
Per-scene sidecars (E03): beside each moved film EXR the driver writes
``<exr-stem>_header.json`` (the serialized EXR header; an {"error": ...} doc when
the OpenEXR bindings are missing or the file is unreadable — never a crash), and
ONE per scene entry ``<scene-name>_scene_info.json`` (builder_version, flags,
pbrt_sha). The manifest is run-keyed append-only (see catgen.manifest).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from scene_catalog import FAMILY_BUILDERS, duplicate_expanded_names, expand_scenes, validate_catalog

from catgen.manifest import (
    build_manifest,
    build_validation_failure_manifest,
    write_manifest,
)

REPO = Path(__file__).resolve().parents[2]

DEFAULT_TIMEOUT_S = 1800.0  # E02-REQ-08: 30 minutes; --timeout overrides
STATE_DIRNAME = ".catgen"  # resume file lives beside the output root, never committed
TAIL_BYTES = 4000  # bounded stderr snippet kept as a failure reason

# Film file the builders fix internally: out/<family>[_spectral].exr relative to repo root.
# Tunnel renders one per view; everything else writes one per run.
FILM_SUFFIX = "_spectral"  # with --film spectral (default); "" with --film rgb


@dataclass
class EntryResult:
    """One expanded catalog entry's outcome, as recorded in the manifest."""

    name: str
    family: str
    state: str = "pending"
    build_cmd: list[str] | None = None
    render_cmd: list[str] | None = None
    scene_files: list[str] | None = None
    exrs: list[str] | None = None
    header_jsons: list[str] = field(default_factory=list)
    scene_info_json: str | None = None
    duration_s: float | None = None
    returncode: int | None = None
    error: str | None = None

    def as_dict(self) -> dict:
        return {
            "family": self.family,
            "build_cmd": self.build_cmd,
            "render_cmd": self.render_cmd,
            "scene_files": self.scene_files,
            "exrs": self.exrs,
            "header_jsons": self.header_jsons,
            "scene_info_json": self.scene_info_json,
            "duration_s": self.duration_s,
            "state": self.state,
            "returncode": self.returncode,
            "error": self.error,
        }


def pbrt_argv(pbrt: Path, pbrt_args: list | None, scene_file: Path) -> list[str]:
    """pbrt render CLI: paths.pbrt binary + render.pbrt_args, scene file last."""
    return [str(pbrt), *[str(a) for a in (pbrt_args or [])], str(scene_file)]


def flag_value(argv: list[str], flag: str) -> str | None:
    """Value of ``--flag`` in a builder argv (``--flag value`` or ``--flag=value``), else None."""
    for i, a in enumerate(argv):
        if a == flag and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(f"{flag}="):
            return a.split("=", 1)[1]
    return None


def expected_films(family: str, entry_argv: list[str]) -> list[Path]:
    """Repo-relative film path(s) the family builder fixes internally (not overridable by argv).

    highway: out/highway[_spectral].exr (+ optional --film-output override);
    urban: out/urban[_spectral].exr; rural: out/rural[_spectral].exr;
    garage: out/garage[_spectral].exr; tunnel: out/tunnel_<view>[_spectral].exr, TWO
    when --view both (the default) and ONE when a single view is requested.
    """
    film = flag_value(entry_argv, "--film") or "spectral"
    suffix = FILM_SUFFIX if film == "spectral" else ""
    if family == "tunnel":
        view = flag_value(entry_argv, "--view") or "both"
        views = ("outside_in", "inside_out") if view == "both" else (view,)
        return [Path(f"out/tunnel_{v}{suffix}.exr") for v in views]
    if family == "highway":
        override = flag_value(entry_argv, "--film-output")
        if override:
            return [Path(override)]
    return [Path(f"out/{family}{suffix}.exr")]


def run_catalog(
    catalog: Path,
    out_root: Path,
    repo: Path = REPO,
    pipeline_cfg: Path | None = None,
    samples: int | None = None,
    builder_arg: list[str] | None = None,
    dry_run: bool = False,
    batch: int = 0,
    timeout: float = DEFAULT_TIMEOUT_S,
    resume: bool = True,
) -> dict:
    """Validate the catalog, build + render every expanded scene, write <out-root>/manifest.json.

    Validation happens BEFORE any subprocess; an invalid catalog aborts with SystemExit
    (nothing is built). Entry failures do not stop the run — each is recorded in the
    manifest — but a non-zero exit is raised at the end if any entry failed.

    ``dry_run`` prints the full plan (per scene: builder command, pbrt invocation,
    output path) and writes no files at all (E02-REQ-06). ``batch`` caps concurrent
    pbrt processes (E02-REQ-07); ``timeout`` kills a runaway render/process and
    records the reason (E02-REQ-08); ``resume`` replays only scenes the state file
    does not already record as ``ok`` (E02-REQ-09).
    """
    catalog = Path(catalog)
    out_root = Path(out_root)
    repo = Path(repo)

    data, errors = validate_catalog(catalog)
    if errors:
        for err in errors:
            print(err, file=sys.stderr)
        record_failure_manifest(catalog, out_root, _pipeline_path(pipeline_cfg, repo), errors)
        raise SystemExit(f"error: catalog validation failed ({len(errors)} problem(s)): {catalog}")
    duplicates = duplicate_expanded_names(data)
    if duplicates:
        for d in duplicates:
            print(f"error: duplicate expanded scene name: '{d}'", file=sys.stderr)
        errors = [f"error: duplicate expanded scene name: '{d}'" for d in duplicates]
        record_failure_manifest(catalog, out_root, _pipeline_path(pipeline_cfg, repo), errors)
        raise SystemExit(f"error: duplicate expanded scene names: {catalog}")

    pipeline = _load_pipeline(pipeline_cfg, repo)
    pbrt = Path(pipeline.get("pbrt") or "third_party/pbrt-v4/build/pbrt")
    if not pbrt.is_absolute():
        pbrt = repo / pbrt
    pbrt_args = pipeline.get("pbrt_args") or []

    scenes = expand_scenes(data)

    if dry_run:
        _print_plan(scenes, out_root, repo, pbrt, pbrt_args, samples, builder_arg or [])
        return {}

    if batch and batch > 1:
        entries = _run_batched(
            batch, scenes, out_root, repo, pbrt, pbrt_args, samples, builder_arg or [], timeout=timeout, resume=resume
        )
    else:
        entries = _run_sequential(
            scenes, out_root, repo, pbrt, pbrt_args, samples, builder_arg or [], timeout=timeout, resume=resume
        )

    _save_state(out_root, entries)
    manifest = build_manifest(catalog, out_root, _pipeline_path(pipeline_cfg, repo), entries)
    path = write_manifest(out_root, manifest)

    failed = [name for name, r in entries.items() if r.state != "ok"]
    if failed:
        for name in failed:
            r = entries[name]
            print(f"error: scene '{name}': {r.state}: returncode={r.returncode}: {r.error}", file=sys.stderr)
        raise SystemExit(f"error: {len(failed)} of {len(entries)} catalog entries failed: {failed}")
    print(f"catalog {catalog.name}: {len(entries)} scene(s) ok; manifest: {path}")
    return manifest


def _build_argv(
    family: str, entry_args: list[str], out_dir: Path, repo: Path, samples: int | None, builder_arg: list[str]
) -> list[str]:
    """The builder command for one scene: interpreter, builder script, --out-dir, entry args."""
    argv = [sys.executable, str(repo / FAMILY_BUILDERS[family]), "--out-dir", str(out_dir)]
    argv += list(entry_args) + list(builder_arg)
    if samples is not None:
        argv += ["--pixelsamples", str(int(samples))]
    return argv


def _print_plan(
    scenes, out_root: Path, repo: Path, pbrt: Path, pbrt_args: list, samples: int | None, builder_arg: list[str]
) -> None:
    """E02-REQ-06 dry-run: print each scene's builder command, pbrt invocation, output path."""
    out_root = Path(out_root)
    for name, family, entry_args in scenes:
        out_dir = out_root / family / name
        argv = _build_argv(family, entry_args, out_dir, repo, samples, builder_arg)
        print(f"scene {name} (family {family}):")
        print(f"  builder: {' '.join(argv)}")
        for scene_file in _planned_scene_files(family, entry_args):
            print(f"  pbrt: {' '.join(pbrt_argv(pbrt, pbrt_args, scene_file))}")
        print(f"  output: {out_dir}")


def _planned_scene_files(family: str, entry_args: list[str]) -> list[str]:
    """The scene .pbrt name(s) a family builder writes under --out-dir (dry-run listing only)."""
    if family == "tunnel":
        view = flag_value(entry_args, "--view") or "both"
        if view == "both":
            return ["tunnel_outside_in.pbrt", "tunnel_inside_out.pbrt"]
        return [f"tunnel_{view}.pbrt"]
    return [f"{family}.pbrt"]


def _resume_entry(name: str, family: str, prev: dict) -> EntryResult:
    """A recorded-success entry carried into the new run without re-rendering (E02-REQ-09)."""
    return EntryResult(
        name=name,
        family=family,
        state="ok",
        duration_s=prev.get("duration_s"),
        render_cmd=prev.get("render_cmd"),
        scene_files=prev.get("scene_files"),
        exrs=prev.get("exrs"),
        returncode=prev.get("returncode", 0),
    )


def _run_sequential(
    scenes,
    out_root: Path,
    repo: Path,
    pbrt: Path,
    pbrt_args: list,
    samples: int | None,
    builder_arg: list[str],
    timeout: float,
    resume: bool = True,
) -> dict:
    """Run every scene in catalog order, one at a time, honouring the resume state file."""
    state = _load_state(out_root) if resume else {}
    entries: dict[str, EntryResult] = {}
    for name, family, entry_args in scenes:
        prev = state.get(name) or {}
        if prev.get("state") == "ok":
            entries[name] = _resume_entry(name, family, prev)
            continue
        entries[name] = _run_entry(
            name, family, entry_args, out_root, repo, pbrt, pbrt_args, samples, builder_arg, timeout=timeout
        )
        _save_state(out_root, entries)
    return entries


def _run_batched(
    batch: int,
    scenes,
    out_root: Path,
    repo: Path,
    pbrt: Path,
    pbrt_args: list,
    samples: int | None,
    builder_arg: list[str],
    timeout: float,
    resume: bool = True,
) -> dict:
    """E02-REQ-07: render at most ``batch`` scenes concurrently; the rest queue in catalog order.

    Scenes are submitted in catalog order; ThreadPoolExecutor's bounded workers keep at
    most ``batch`` running at any moment. Same-family builders share a fixed repo-relative
    film output path (out/<family>[_spectral].exr), so same-family scenes take a per-family
    lock around _run_entry to avoid clobbering each other's films; different families run
    concurrently up to the batch cap.
    """
    state = _load_state(out_root) if resume else {}
    entries: dict[str, EntryResult] = {}
    pending: list[tuple[str, str, list[str]]] = []
    for name, family, entry_args in scenes:
        prev = state.get(name) or {}
        if prev.get("state") == "ok":
            entries[name] = _resume_entry(name, family, prev)
        else:
            pending.append((name, family, entry_args))

    family_locks: dict[str, threading.Lock] = {}
    for _name, family, _entry_args in pending:
        if family not in family_locks:
            family_locks[family] = threading.Lock()

    def _run_entry_locked(
        name: str,
        family: str,
        entry_args: list[str],
        out_root: Path,
        repo: Path,
        pbrt: Path,
        pbrt_args: list,
        samples: int | None,
        builder_arg: list[str],
        timeout: float,
    ) -> EntryResult:
        with family_locks[family]:
            return _run_entry(
                name, family, entry_args, out_root, repo, pbrt, pbrt_args, samples, builder_arg, timeout=timeout
            )

    with ThreadPoolExecutor(max_workers=min(batch, len(pending) or 1)) as pool:
        futures = [
            pool.submit(
                _run_entry_locked,
                name,
                family,
                entry_args,
                out_root,
                repo,
                pbrt,
                pbrt_args,
                samples,
                builder_arg,
                timeout,
            )
            for name, family, entry_args in pending
        ]
        for future in as_completed(futures):
            res = future.result()
            entries[res.name] = res
            _save_state(out_root, entries)
    return entries


def _load_state(out_root: Path) -> dict:
    """Read <out-root>/.catgen/state.json; empty dict when absent or unreadable."""
    path = Path(out_root) / STATE_DIRNAME / "state.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return data.get("scenes") or {}


_STATE_LOCK = threading.Lock()


def _save_state(out_root: Path, entries: dict) -> None:
    """Record every scene's state/duration/failure reason in <out-root>/.catgen/state.json.

    Lock-serialized so concurrent batched saves never interleave partial writes.
    """
    path = Path(out_root) / STATE_DIRNAME / "state.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scenes": {name: r.as_dict() for name, r in entries.items()},
    }
    tmp = path.with_suffix(".json.tmp")
    with _STATE_LOCK:
        tmp.write_text(json.dumps(doc, indent=2) + "\n")
        os.replace(tmp, path)


def _run_tracked(argv: list[str], timeout: float, cwd: Path | None = None) -> subprocess.CompletedProcess:
    """subprocess.run with a timeout; a timeout kill surfaces as a failed completed result
    flagged ``timed_out`` (so the caller can record the distinct "timeout" state)."""
    try:
        cp = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, cwd=str(cwd) if cwd else None)
        cp.timed_out = False
    except subprocess.TimeoutExpired:
        cp = subprocess.CompletedProcess(argv, returncode=-1, stdout="", stderr=f"timed out after {timeout}s")
        cp.timed_out = True
    return cp


def _failure_reason(cp: subprocess.CompletedProcess, fallback: str) -> str:
    """The reason recorded for a failed subprocess: a bounded tail of the child's stderr
    when it produced any (this is where a timeout kill's note lands), else the fallback."""
    err = (cp.stderr or "").strip()
    return err[-TAIL_BYTES:] if len(err) > TAIL_BYTES else err or fallback


def _load_pipeline(pipeline_cfg: Path | None, repo: Path) -> dict:
    """Flatten paths.pbrt + render.pbrt_args from a pipeline YAML (read-only for catgen)."""
    cfg = yaml.safe_load(Path(_pipeline_path(pipeline_cfg, repo)).read_text()) or {}
    paths = cfg.get("paths") or {}
    render = cfg.get("render") or {}
    return {"pbrt": paths.get("pbrt"), "pbrt_args": render.get("pbrt_args")}


def _pipeline_path(pipeline_cfg: Path | None, repo: Path) -> Path:
    return Path(pipeline_cfg) if pipeline_cfg else repo / "config" / "pipeline.yaml"


def record_failure_manifest(
    catalog: Path,
    out_root: Path,
    pipeline: Path | None,
    errors: list[str],
) -> Path:
    """Record a validation/duplicate abort in ``<out-root>/manifest.json`` before aborting.

    The failure doc keeps the flat run shape with a top-level ``validation_errors``
    list (the validate_catalog error strings verbatim); no scene entries are
    synthesised. Written through the same append-only merge as a successful run.
    """
    doc = build_validation_failure_manifest(Path(catalog), Path(out_root), pipeline, errors)
    return write_manifest(out_root, doc)


def _run_entry(
    name: str,
    family: str,
    entry_args: list[str],
    out_root: Path,
    repo: Path,
    pbrt: Path,
    pbrt_args: list,
    samples: int | None,
    builder_arg: list[str],
    timeout: float = DEFAULT_TIMEOUT_S,
) -> EntryResult:
    """Build one scene under <out-root>/<family>/<scene>/, render every scene file it wrote.

    E02-REQ-08: subprocess.run(timeout=timeout) kills a runaway builder/pbrt process
    (subprocess.run kills the child and raises TimeoutExpired); the reason is recorded
    on the entry as the failure reason.
    """
    res = EntryResult(name=name, family=family)
    out_dir = Path(out_root) / family / name
    out_dir.mkdir(parents=True, exist_ok=True)

    argv = _build_argv(family, entry_args, out_dir, repo, samples, builder_arg)
    res.build_cmd = argv

    t0 = time.time()
    cp = _run_tracked(argv, timeout, cwd=repo)
    res.returncode = cp.returncode
    if cp.returncode != 0:
        res.state = "timeout" if getattr(cp, "timed_out", False) else "build_failed"
        res.duration_s = round(time.time() - t0, 3)
        res.error = _failure_reason(cp, f"builder exited {cp.returncode}: {' '.join(argv[:2])}")
        return res

    scene_files = sorted(out_dir.glob("*.pbrt"))
    if not scene_files:
        res.state = "build_failed"
        res.duration_s = round(time.time() - t0, 3)
        res.error = f"builder wrote no scene file in {out_dir}"
        return res
    res.scene_files = [str(p) for p in scene_files]

    render_cmds: list[list[str]] = []
    timed_out = False
    try:
        for scene_file in scene_files:
            cmd = pbrt_argv(pbrt, pbrt_args, scene_file)
            render_cmds.append(cmd)
            proc = _run_tracked(cmd, timeout)
            if proc.returncode != 0:
                timed_out = getattr(proc, "timed_out", False)
                raise RuntimeError(_failure_reason(proc, f"pbrt exited {proc.returncode} rendering {scene_file.name}"))
    except RuntimeError as exc:
        res.state = "timeout" if timed_out else "render_failed"
        res.render_cmd = render_cmds[0] if render_cmds else None
        res.duration_s = round(time.time() - t0, 3)
        res.error = str(exc)
        return res

    # The builders write the film to a repo-relative out/ path fixed inside the
    # builder; move exactly the films this run expects into the per-scene dir.
    moved_exrs = _move_films(family, argv, res.name, out_dir, repo)
    res.exrs = [str(p) for p in moved_exrs]
    res.header_jsons = [str(_write_header_sidecar(p, out_dir)) for p in moved_exrs]
    res.scene_info_json = str(_write_scene_info(out_dir, res.name, family, argv, repo))
    if render_cmds:
        res.render_cmd = render_cmds[-1]
    res.state = "ok"
    res.duration_s = round(time.time() - t0, 3)
    return res


def _exr_header_doc(path: Path) -> dict:
    """Serialize an EXR file's header to a JSON-safe dict.

    On missing OpenEXR bindings or an unreadable file return ``{"error": "..."}``
    — metadata writing never crashes a run that already rendered.
    """
    try:
        import OpenEXR
    except ImportError as exc:
        return {"error": f"OpenEXR bindings unavailable: {exc}"}
    try:
        with OpenEXR.File(str(path), header_only=True) as f:
            hdr = f.header()
            doc = {
                "compression": _hdr_value(hdr, "compression"),
                "lineOrder": _hdr_value(hdr, "lineOrder"),
                "dataWindow": _hdr_value(hdr, "dataWindow"),
                "displayWindow": _hdr_value(hdr, "displayWindow"),
                "pixelAspectRatio": _hdr_value(hdr, "pixelAspectRatio"),
                "channels": {},
            }
            pixel_types = _pixel_type_names(path)
            for ch in _channel_records(hdr.get("channels")):
                ch["pixelType"] = pixel_types.get(ch["name"], ch["pixelType"])
                doc["channels"][ch["name"]] = {
                    "pixelType": ch["pixelType"],
                    "xSampling": ch["xSampling"],
                    "ySampling": ch["ySampling"],
                }
        return doc
    except Exception as exc:
        return {"error": f"unreadable EXR {path}: {exc}"}


def _pixel_type_names(path: Path) -> dict:
    """Channel name → pixelType name (UINT/HALF/FLOAT), derived from the decoded pixel dtype.

    The OpenEXR >= 3.x ``Channel.type`` binding raises on header-only reads, so the
    type is recovered from the pixel array dtype of a full read; {} on any failure.
    """
    try:
        import OpenEXR

        with OpenEXR.File(str(path), separate_channels=True) as f:
            chans = f.channels()
            out: dict = {}
            for key, ch in dict(chans).items():
                arr = getattr(ch, "pixels", None)
                dtype = getattr(arr, "dtype", None)
                kind = getattr(dtype, "kind", None)
                itemsize = getattr(dtype, "itemsize", None)
                name = getattr(ch, "name", None) or key
                if kind == "u":
                    out[name] = "UINT"
                elif kind == "f" and itemsize == 4:
                    out[name] = "FLOAT"
                elif kind == "f":
                    out[name] = "HALF"
            return out
    except Exception:
        return {}


def _hdr_value(hdr, key):
    """JSON-safe value of a header attribute (enums → name, boxes/arrays → list)."""
    val = hdr.get(key) if isinstance(hdr, dict) else None
    return _json_safe(val)


def _json_safe(val):
    if val is None or isinstance(val, (str, bool, int, float)):
        return val
    name = getattr(val, "name", None)
    if name is not None:
        return name
    if isinstance(val, dict):
        return {str(k): _json_safe(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_json_safe(v) for v in val]
    try:
        import numpy as np

        if isinstance(val, np.ndarray):
            return [_json_safe(v) for v in val.tolist()]
    except ImportError:
        pass
    return str(val)


def _channel_records(channels) -> list:
    """Normalise OpenEXR channel listings to dicts with name/xSampling/ySampling.

    The >=3.x API hands back a list of ``OpenEXR.Channel``; the legacy
    Imath-style header uses ``{name: Channel}`` dicts.
    """
    records = []
    if not channels:
        return records
    if hasattr(channels, "items"):
        items: list = [(k, v) for k, v in channels.items()]
    else:
        items = [(None, c) for c in channels]
    for name, ch in items:
        rec = {"name": getattr(ch, "name", None) or name or str(ch)}
        for attr in ("xSampling", "ySampling"):
            val = getattr(ch, attr, None)
            rec[attr] = int(val) if isinstance(val, int) else None
        rec["pixelType"] = _enum_name(ch, "type")  # header-only binding is unreliable; see _pixel_type_names
        records.append(rec)
    return records


def _enum_name(obj, attr: str):
    """Name of an OpenEXR enum-ish member ('type') whether stored as value or callable."""
    val = getattr(obj, attr, None)
    if callable(val):
        try:
            val = val()
        except Exception:
            return None
    name = getattr(val, "name", None)
    if name is not None:
        return name
    return str(val) if val is not None else None


def _write_header_sidecar(exr: Path, scene_dir: Path) -> Path:
    """Write ``<exr-stem>_header.json`` beside the film; never raises."""
    dst = Path(scene_dir) / f"{exr.stem}_header.json"
    doc = _exr_header_doc(exr)
    dst.write_text(json.dumps(doc, indent=2) + "\n")
    return dst


def _builder_version(family: str, repo: Path) -> str:
    """Source revision of the family builder: HEAD of its file in the repo, else "unknown"."""
    builder_rel = FAMILY_BUILDERS.get(family)
    if not builder_rel:
        return "unknown"
    try:
        cp = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", f"HEAD:{builder_rel}"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if cp.returncode == 0 and cp.stdout.strip():
            return cp.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def _pbrt_sha(repo: Path) -> str:
    """HEAD of the pbrt-v4 submodule, else "unknown"."""
    try:
        cp = subprocess.run(
            ["git", "-C", str(repo / "third_party" / "pbrt-v4"), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if cp.returncode == 0 and cp.stdout.strip():
            return cp.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def _write_scene_info(scene_dir: Path, name: str, family: str, entry_argv: list[str], repo: Path) -> Path:
    """Write ONE ``<scene-name>_scene_info.json`` per scene entry: builder_version, flags, pbrt_sha."""
    doc = {
        "builder_version": _builder_version(family, repo),
        "flags": [str(a) for a in entry_argv],
        "pbrt_sha": _pbrt_sha(repo),
    }
    dst = Path(scene_dir) / f"{name}_scene_info.json"
    dst.write_text(json.dumps(doc, indent=2) + "\n")
    return dst


def _move_films(family: str, argv: list[str], name: str, out_dir: Path, repo: Path) -> list[Path]:
    """Move the run's expected film EXR(s) from out/ into <out-root>/<family>/<scene>/.

    Films from an earlier run (same fixed out/ path) must not be mistaken for this
    run's output: anything already there is removed first, and a missing film after
    the run is recorded as an error by the caller's scene-file check downstream.
    """
    scene_dir = Path(out_dir)
    moved: list[Path] = []
    for rel in expected_films(family, argv):
        src = Path(repo) / rel
        dst = scene_dir / src.name
        if dst.exists():
            dst.unlink()
        if src.is_file():
            shutil.move(str(src), str(dst))
            moved.append(dst)
    return moved
