"""Driver: validate a catalog, then build + render every expanded scene, sequentially.

The driver never changes a builder's behaviour: argv handed to each family builder
contains only the builder's own CLI plus --out-dir (accepted by all five) — never a
--name/--film-output flag the builder's argparse would reject. A catalog entry may
carry any flag its family builder accepts; catgen appends nothing beyond --out-dir,
and the optional --samples override rides on the builder's --pixelsamples. Film EXR
paths are fixed INSIDE the builders at repo-relative out/ locations: after the
builder exits the driver moves exactly the expected film(s) into the per-scene dir,
then renders every scene .pbrt it finds with the pipeline's pbrt.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import yaml
from scene_catalog import FAMILY_BUILDERS, duplicate_expanded_names, expand_scenes, validate_catalog

from catgen.manifest import build_manifest, write_manifest

REPO = Path(__file__).resolve().parents[2]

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
) -> dict:
    """Validate the catalog, build + render every expanded scene, write <out-root>/manifest.json.

    Validation happens BEFORE any subprocess; an invalid catalog aborts with SystemExit
    (nothing is built). Entry failures do not stop the run — each is recorded in the
    manifest — but a non-zero exit is raised at the end if any entry failed.
    """
    catalog = Path(catalog)
    out_root = Path(out_root)
    repo = Path(repo)

    data, errors = validate_catalog(catalog)
    if errors:
        for err in errors:
            print(err, file=sys.stderr)
        raise SystemExit(f"error: catalog validation failed ({len(errors)} problem(s)): {catalog}")
    duplicates = duplicate_expanded_names(data)
    if duplicates:
        for d in duplicates:
            print(f"error: duplicate expanded scene name: '{d}'", file=sys.stderr)
        raise SystemExit(f"error: duplicate expanded scene names: {catalog}")

    pipeline = _load_pipeline(pipeline_cfg, repo)
    pbrt = Path(pipeline.get("pbrt") or "third_party/pbrt-v4/build/pbrt")
    if not pbrt.is_absolute():
        pbrt = repo / pbrt
    pbrt_args = pipeline.get("pbrt_args") or []

    entries: dict[str, EntryResult] = {}
    for name, family, entry_args in expand_scenes(data):
        entries[name] = _run_entry(
            name, family, entry_args, out_root, repo, pbrt, pbrt_args, samples, builder_arg or []
        )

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


def _load_pipeline(pipeline_cfg: Path | None, repo: Path) -> dict:
    """Flatten paths.pbrt + render.pbrt_args from a pipeline YAML (read-only for catgen)."""
    cfg = yaml.safe_load(Path(_pipeline_path(pipeline_cfg, repo)).read_text()) or {}
    paths = cfg.get("paths") or {}
    render = cfg.get("render") or {}
    return {"pbrt": paths.get("pbrt"), "pbrt_args": render.get("pbrt_args")}


def _pipeline_path(pipeline_cfg: Path | None, repo: Path) -> Path:
    return Path(pipeline_cfg) if pipeline_cfg else repo / "config" / "pipeline.yaml"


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
) -> EntryResult:
    """Build one scene under <out-root>/<family>/<scene>/, render every scene file it wrote."""
    res = EntryResult(name=name, family=family)
    out_dir = Path(out_root) / family / name
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    argv = [sys.executable, str(repo / FAMILY_BUILDERS[family]), "--out-dir", str(out_dir)]
    argv += list(entry_args) + list(builder_arg)
    if samples is not None:
        argv += ["--pixelsamples", str(int(samples))]
    res.build_cmd = argv

    t0 = time.time()
    cp = subprocess.run(argv)
    res.returncode = cp.returncode
    if cp.returncode != 0:
        res.state = "build_failed"
        res.duration_s = round(time.time() - t0, 3)
        res.error = f"builder exited {cp.returncode}: {' '.join(argv[:2])}"
        return res

    scene_files = sorted(out_dir.glob("*.pbrt"))
    if not scene_files:
        res.state = "build_failed"
        res.duration_s = round(time.time() - t0, 3)
        res.error = f"builder wrote no scene file in {out_dir}"
        return res
    res.scene_files = [str(p) for p in scene_files]

    render_cmds: list[list[str]] = []
    try:
        for scene_file in scene_files:
            cmd = pbrt_argv(pbrt, pbrt_args, scene_file)
            render_cmds.append(cmd)
            proc = subprocess.run(cmd)
            if proc.returncode != 0:
                raise RuntimeError(f"pbrt exited {proc.returncode} rendering {scene_file.name}")
    except RuntimeError as exc:
        res.state = "render_failed"
        res.render_cmd = render_cmds[0] if render_cmds else None
        res.duration_s = round(time.time() - t0, 3)
        res.error = str(exc)
        return res

    # The builders write the film to a repo-relative out/ path fixed inside the
    # builder; move exactly the films this run expects into the per-scene dir.
    res.exrs = [str(p) for p in _move_films(family, argv, res.name, out_dir, repo)]
    if render_cmds:
        res.render_cmd = render_cmds[-1]
    res.state = "ok"
    res.duration_s = round(time.time() - t0, 3)
    return res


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
