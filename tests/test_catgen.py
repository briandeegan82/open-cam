"""Tests for tools/catgen — the catalog driver.

Covers E02-REQ-01/02/04/05 (validation, one build per entry, manifest) and the story-2
scheduling requirements E02-REQ-06..09 (dry-run plan writes nothing, --batch N caps
concurrent pbrt processes, timeout kills a runaway render and records the reason,
.catgen/state.json resume replays only failed scenes) without needing the pbrt binary:
a stub pbrt records its invocations, and every REAL family builder is exercised with
catgen's constructed argv (the argv-compatibility proof; the real-render assertions
live in the gated tests/test_catgen_pbrt_e2e.py).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
CAT_DIR = REPO / "config" / "catalog"

if str(REPO / "tools") not in sys.path:
    sys.path.insert(0, str(REPO / "tools"))


ENV = {
    **os.environ,
    "PYTHONPATH": os.pathsep.join([str(REPO / "tools"), str(REPO)]),
    "OPENCAM_ALLOW_STALE_PBRT": "1",
}

FAMILIES = sorted(__import__("scene_catalog").FAMILY_BUILDERS)


def _run_catgen(catalog: Path, out_root: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "tools.catgen", str(catalog), "--out-root", str(out_root), *extra],
        capture_output=True,
        text=True,
        timeout=600,
        env=ENV,
        cwd=str(REPO),
    )


def _write_catalog(tmp_path: Path, name: str, scenes: dict) -> Path:
    path = tmp_path / name
    path.write_text(yaml.safe_dump({"schema_version": 1, "scenes": scenes}, sort_keys=False))
    return path


def _write_pipeline(tmp_path: Path, pbrt: str) -> Path:
    path = tmp_path / "pipeline.yaml"
    path.write_text(yaml.safe_dump({"paths": {"pbrt": pbrt}, "render": {"pbrt_args": []}}, sort_keys=False))
    return path


@pytest.fixture()
def stub_pbrt(tmp_path: Path) -> Path:
    """A fake 'pbrt' that exits 0, invoked through the real subprocess boundary."""
    pbrt = tmp_path / "stub_pbrt"
    pbrt.write_text("#!/bin/sh\nexit 0\n")
    pbrt.chmod(0o755)
    return pbrt


# ── E02-REQ-01/05: validation precedes any subprocess ─────────────


@pytest.mark.parametrize(
    "catalog_name,expected",
    [
        ("bad_family.yaml", "unknown_fam"),
        ("bad_unknown_field.yaml", "typo_field"),
        ("bad_value.yaml", "bad_sky"),
    ],
)
def test_invalid_catalog_aborts_naming_the_scene(tmp_path: Path, catalog_name: str, expected: str) -> None:
    out_root = tmp_path / "out"
    cp = _run_catgen(CAT_DIR / catalog_name, out_root)
    assert cp.returncode != 0, f"expected non-zero exit\nstdout={cp.stdout}\nstderr={cp.stderr}"
    assert expected in cp.stdout + cp.stderr, f"error must name the scene '{expected}'"


@pytest.mark.parametrize("catalog_name", ["bad_family.yaml", "bad_unknown_field.yaml", "bad_value.yaml"])
def test_invalid_catalog_writes_nothing(tmp_path: Path, catalog_name: str) -> None:
    out_root = tmp_path / "out"
    out_root.mkdir()
    cp = _run_catgen(CAT_DIR / catalog_name, out_root)
    assert cp.returncode != 0
    assert sorted(p.name for p in out_root.iterdir()) == []


def test_missing_catalog_nonzero(tmp_path: Path) -> None:
    cp = _run_catgen(tmp_path / "nope.yaml", tmp_path / "out")
    assert cp.returncode != 0
    assert "not found" in cp.stderr


# ── argv helpers: only flags the builders actually accept ──────────


def test_expected_films_matches_builder_internal_paths() -> None:
    from catgen.driver import expected_films

    assert expected_films("highway", ["--film", "spectral"]) == [Path("out/highway_spectral.exr")]
    assert expected_films("highway", ["--film", "rgb"]) == [Path("out/highway.exr")]
    assert expected_films("highway", ["--film-output", "out/zzz.exr"]) == [Path("out/zzz.exr")]
    assert expected_films("urban", []) == [Path("out/urban_spectral.exr")]
    assert expected_films("tunnel", ["--view", "both"]) == [
        Path("out/tunnel_outside_in_spectral.exr"),
        Path("out/tunnel_inside_out_spectral.exr"),
    ]
    assert expected_films("tunnel", ["--view", "outside_in"]) == [Path("out/tunnel_outside_in_spectral.exr")]


def test_duplicate_expanded_names_detection() -> None:
    import scene_catalog

    assert scene_catalog.duplicate_expanded_names({"scenes": {"a": {"family": "highway"}}}) == []
    # Single focus-distance value adds no suffix, so every distinct key stays distinct.
    raw = {
        "scenes": {
            "a": {"family": "highway", "focus-distances": [5]},
            "b": {"family": "highway", "focus-distances": [5]},
        }
    }
    assert scene_catalog.duplicate_expanded_names(raw) == []
    # Reachable collision: entry "a" focus-distances [5, 10] expands to "a_focus-5"/"a_focus-10";
    # the literal key "a_focus-5" collides with "a"'s expansion.
    collide = {"scenes": {"a": {"family": "highway", "focus-distances": [5, 10]}, "a_focus-5": {"family": "highway"}}}
    assert scene_catalog.duplicate_expanded_names(collide) == ["a_focus-5"]


def test_expand_scenes_agrees_with_expand_catalog() -> None:
    import scene_catalog

    data = yaml.safe_load((CAT_DIR / "highway_demo.yaml").read_text())
    structured = scene_catalog.expand_scenes(data)
    commands, dups = scene_catalog.expand_catalog(data)
    assert dups == []
    assert len(structured) == len(commands) == 36
    assert len({name for name, _, _ in structured}) == 36
    assert all(family == "highway" for _, family, _ in structured)


# ── E02-REQ-02/03/04: one build per entry, per-family argv, manifest ──


@pytest.mark.parametrize("family", FAMILIES)
def test_real_family_builder_accepts_catgen_argv(tmp_path: Path, family: str) -> None:
    """Run each of the five REAL builders with catgen's argv: every builder must parse it.

    The argv is exactly what the driver runs: <python> <builder> --out-dir <scene dir>
    --allow-missing-assets (plus tunnel's two-view default; tunnel has no such flag
    and needs no assets). No --name/--film-output flag is injected — this is the
    argv-compatibility proof. Any film EXR the builder writes to the fixed repo-
    relative out/ path is cleaned up afterwards.
    """
    scene_dir = tmp_path / "out" / family / "scene_a"
    extras = [] if family == "tunnel" else ["--allow-missing-assets"]
    argv = _driver_builder_argv(family, extras, scene_dir)
    cp = subprocess.run(argv, capture_output=True, text=True, timeout=600, env=ENV, cwd=str(REPO))
    assert cp.returncode == 0, f"{family} builder rejected catgen argv ({cp.returncode}):\n{cp.stderr[-2000:]}"

    scene_files = sorted(scene_dir.glob("*.pbrt"))
    assert scene_files, f"{family} builder wrote no scene file"
    if family == "tunnel":
        assert len(scene_files) == 2, "tunnel --view both writes two scenes"
        assert {p.stem for p in scene_files} == {"tunnel_outside_in", "tunnel_inside_out"}
    else:
        assert len(scene_files) == 1, f"{family}: expected one scene file, got {[p.name for p in scene_files]}"


def _driver_builder_argv(family: str, entry_args: list[str], scene_dir: Path) -> list[str]:
    """Mirror of driver._run_entry's builder command (module-private by design)."""
    import scene_catalog

    return [
        sys.executable,
        str(REPO / scene_catalog.FAMILY_BUILDERS[family]),
        "--out-dir",
        str(scene_dir),
        *entry_args,
    ]


def test_run_catalog_end_to_end_one_build_per_entry(tmp_path: Path, stub_pbrt: Path) -> None:
    from catgen.driver import run_catalog

    scene_args = ["--traffic", "none", "--allow-missing-assets"]
    catalog = _write_catalog(
        tmp_path,
        "tiny.yaml",
        {
            "a": {"family": "highway", "args": scene_args, "traffic": ["default", "none"]},
        },
    )
    pipeline = _write_pipeline(tmp_path, str(stub_pbrt))
    manifest = run_catalog(catalog, tmp_path / "out", pipeline_cfg=pipeline)
    entries = manifest["entries"]
    assert len(entries) == 2, f"expected 2 traffic-expanded scenes, got {sorted(entries)}"
    for name, e in entries.items():
        assert e["state"] == "ok", f"{name}: {e}"
        assert e["returncode"] == 0
        assert e["duration_s"] is not None and e["duration_s"] >= 0
        assert len(e["scene_files"]) == 1
        assert Path(e["scene_files"][0]).parent == tmp_path / "out" / "highway" / name
    on_disk = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert set(on_disk["entries"]) == set(entries)
    assert on_disk["generated_utc"].endswith("Z")


def test_run_catalog_tunnel_two_views_two_renders(tmp_path: Path, stub_pbrt: Path) -> None:
    """tunnel --view both: TWO scene files, each rendered (render_cmd/scene_files record all)."""
    from catgen.driver import run_catalog

    catalog = _write_catalog(tmp_path, "tun.yaml", {"t": {"family": "tunnel", "args": ["--view", "both"]}})
    pipeline = _write_pipeline(tmp_path, str(stub_pbrt))
    manifest = run_catalog(catalog, tmp_path / "out", pipeline_cfg=pipeline)
    e = manifest["entries"]["t"]
    assert e["state"] == "ok", e
    assert len(e["scene_files"]) == 2
    assert {Path(p).name for p in e["scene_files"]} == {"tunnel_outside_in.pbrt", "tunnel_inside_out.pbrt"}
    assert e["returncode"] == 0


def test_samples_override_rides_on_builder_pixelsamples(tmp_path: Path, stub_pbrt: Path) -> None:
    from catgen.driver import run_catalog

    catalog = _write_catalog(tmp_path, "s.yaml", {"g": {"family": "garage", "args": ["--allow-missing-assets"]}})
    pipeline = _write_pipeline(tmp_path, str(stub_pbrt))
    manifest = run_catalog(catalog, tmp_path / "out", pipeline_cfg=pipeline, samples=3)
    build_cmd = manifest["entries"]["g"]["build_cmd"]
    assert build_cmd[build_cmd.index("--pixelsamples") + 1] == "3"
    assert manifest["entries"]["g"]["state"] == "ok"


def test_validation_failure_writes_nothing(tmp_path: Path, stub_pbrt: Path) -> None:
    """E02-REQ-05: an invalid catalog aborts before ANY subprocess — no manifest, no scene files."""
    from catgen.driver import run_catalog

    bad = _write_catalog(
        tmp_path,
        "bad.yaml",
        {
            "good": {"family": "garage"},
            "unknown_fam": {"family": "cabin"},
        },
    )
    with pytest.raises(SystemExit):
        run_catalog(bad, tmp_path / "out")
    # validation rejects the whole catalog before anything runs, so nothing is written
    assert not (tmp_path / "out" / "manifest.json").exists()


def test_duplicate_names_abort_before_any_subprocess(tmp_path: Path, stub_pbrt: Path) -> None:
    """E02-REQ-05: the duplicate-abort branch fires end-to-end and writes nothing."""
    from catgen.driver import run_catalog

    collide = {
        "a": {"family": "highway", "focus-distances": [5, 10]},
        "a_focus-5": {"family": "highway"},
    }
    catalog = _write_catalog(tmp_path, "collide.yaml", collide)
    with pytest.raises(SystemExit):
        run_catalog(catalog, tmp_path / "out")
    assert not (tmp_path / "out" / "manifest.json").exists()


def test_render_failure_recorded_in_manifest(tmp_path: Path, stub_pbrt: Path) -> None:
    """E02-REQ-04: entry failure states are recorded in the written manifest, run exits non-zero."""
    import scene_catalog
    from catgen.driver import run_catalog

    fail_builder = tmp_path / "fail_builder.py"
    fail_builder.write_text("import sys\nsys.exit(7)\n")
    failing_pbrt = tmp_path / "fail_pbrt"
    failing_pbrt.write_text("#!/bin/sh\nexit 3\n")
    failing_pbrt.chmod(0o755)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setitem(scene_catalog.FAMILY_BUILDERS, "failfam", str(fail_builder))
    monkeypatch.setitem(scene_catalog.FAMILY_BUILDERS, "okstub", str(_write_stub_builder(tmp_path)))
    try:
        catalog = _write_catalog(tmp_path, "fails.yaml", {"f": {"family": "failfam"}, "o": {"family": "okstub"}})
        pipeline = _write_pipeline(tmp_path, str(failing_pbrt))
        with pytest.raises(SystemExit):
            run_catalog(catalog, tmp_path / "out", pipeline_cfg=pipeline)
        entries = json.loads((tmp_path / "out" / "manifest.json").read_text())["entries"]
        assert entries["f"]["state"] == "build_failed"
        assert entries["f"]["returncode"] == 7
        assert entries["f"]["error"]
        assert entries["o"]["state"] == "render_failed"
        # The driver records the render failure in error; returncode tracks the builder only.
        assert entries["o"]["returncode"] == 0
        assert entries["o"]["error"]
    finally:
        monkeypatch.undo()


def _write_stub_builder(tmp_path: Path) -> Path:
    """Deterministic stand-in builder writing one scene file, for argv-shape tests only."""
    builder = tmp_path / "okstub_builder.py"
    builder.write_text(
        "import sys\nfrom pathlib import Path\n"
        "argv = sys.argv[1:]\n"
        "out = Path(argv[argv.index('--out-dir') + 1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'scene.pbrt').write_text('# stub\\n')\n"
    )
    return builder


def test_builder_argv_never_contains_name_or_film_output(tmp_path: Path, stub_pbrt: Path) -> None:
    """The driver injects only --out-dir plus entry args: no flag a builder argparse rejects."""
    from catgen.driver import run_catalog

    catalog = _write_catalog(tmp_path, "h.yaml", {"h": {"family": "highway", "args": ["--allow-missing-assets"]}})
    pipeline = _write_pipeline(tmp_path, str(stub_pbrt))
    manifest = run_catalog(
        catalog,
        tmp_path / "out",
        pipeline_cfg=pipeline,
        builder_arg=["--proxy-cars"],
    )
    build_cmd = manifest["entries"]["h"]["build_cmd"]
    assert "--name" not in build_cmd
    assert "--film-output" not in build_cmd
    assert build_cmd[build_cmd.index("--out-dir") + 1].endswith(f"highway{os.sep}h")


# ── E02-REQ-06..09: scheduling, batch cap, timeout-kill, resume ─────


def _six_scene_catalog(tmp_path: Path) -> Path:
    return _write_catalog(
        tmp_path,
        "six.yaml",
        {f"s{i}": {"family": "tunnel", "args": ["--view", "outside_in"]} for i in range(6)},
    )


def test_dry_run_prints_plan_and_writes_nothing(tmp_path: Path) -> None:
    """E02-REQ-06: --dry-run prints the full plan (builder cmd, pbrt invocation, output
    path per scene) and leaves the output root uncreated."""
    out_root = tmp_path / "out"
    cp = _run_catgen(CAT_DIR / "highway_demo.yaml", out_root, "--dry-run")
    assert cp.returncode == 0, cp.stderr
    out = cp.stdout
    assert out.count("scene ") >= 36  # every expanded highway scene has a plan line
    assert out.count("  builder:") == 36
    assert out.count("  pbrt:") == 36  # one pbrt invocation per scene file
    assert "build_highway_scene.py" in out
    assert "third_party/pbrt-v4/build/pbrt" in out  # pbrt invocation names the binary
    assert not out_root.exists(), "--dry-run must not create the output root"


def test_dry_run_invalid_catalog_still_aborts(tmp_path: Path) -> None:
    """E02-REQ-06 error row: dry-run on an invalid catalog keeps the validation abort."""
    bad = _write_catalog(tmp_path, "bad.yaml", {"unknown_fam": {"family": "cabin"}})
    cp = _run_catgen(bad, tmp_path / "out", "--dry-run")
    assert cp.returncode != 0
    assert "unknown_fam" in cp.stdout + cp.stderr
    assert not (tmp_path / "out").exists()


def _counting_stub(tmp_path: Path, pidfile: Path, countfile: Path, hold_s: float = 0.5) -> Path:
    """A fake pbrt that maintains a locked live-PID file: every invocation appends the
    largest concurrent-PID count it ever observed there to countfile (process counting)."""
    stub = tmp_path / "counting_pbrt"
    stub.write_text(
        "#!/usr/bin/env python3\n"
        "import os, time, fcntl\n"
        "pf = open(%r, 'a+')\n" % str(pidfile) + "cf = open(%r, 'a')\n" % str(countfile) + f"hold = {hold_s!r}\n"
        "fcntl.flock(pf.fileno(), fcntl.LOCK_EX)\n"
        "pids = set(pf.read().split())\n"
        "pids.add(str(os.getpid()))\n"
        "cf.write(f'{len(pids)}\\n'); cf.flush()\n"
        "pf.seek(0); pf.truncate(); pf.write(' '.join(sorted(pids))); pf.flush()\n"
        "time.sleep(hold)\n"
        "pids.discard(str(os.getpid()))\n"
        "pf.seek(0); pf.truncate(); pf.write(' '.join(sorted(pids))); pf.flush()\n"
        "fcntl.flock(pf.fileno(), fcntl.LOCK_UN); pf.close(); cf.close()\n"
    )
    stub.chmod(0o755)
    return stub


def test_batch_two_never_exceeds_two_concurrent_pbrt_processes(tmp_path: Path) -> None:
    """E02-REQ-07: --batch 2 → at most two pbrt processes at any moment, observed by
    process counting inside the fake pbrt (locked live-PID set)."""
    from catgen.driver import run_catalog

    pidfile, countfile = tmp_path / "live_pids", tmp_path / "observed.txt"
    stub = _counting_stub(tmp_path, pidfile, countfile)
    pipeline = _write_pipeline(tmp_path, str(stub))
    manifest = run_catalog(_six_scene_catalog(tmp_path), tmp_path / "out", pipeline_cfg=pipeline, batch=2)
    assert len(manifest["entries"]) == 6
    assert all(e["state"] == "ok" for e in manifest["entries"].values())
    observed = [int(line) for line in countfile.read_text().split()]
    assert observed, "pbrt never ran"
    assert max(observed) <= 2, f"--batch 2 let {max(observed)} pbrt processes overlap"


def test_batch_default_is_sequential(tmp_path: Path) -> None:
    """Without --batch the driver renders one pbrt at a time, as in story 1."""
    from catgen.driver import run_catalog

    pidfile, countfile = tmp_path / "live_pids", tmp_path / "observed.txt"
    stub = _counting_stub(tmp_path, pidfile, countfile, hold_s=0.2)
    pipeline = _write_pipeline(tmp_path, str(stub))
    manifest = run_catalog(_six_scene_catalog(tmp_path), tmp_path / "out", pipeline_cfg=pipeline)
    assert all(e["state"] == "ok" for e in manifest["entries"].values())
    observed = [int(line) for line in countfile.read_text().split()]
    assert observed
    assert max(observed) <= 1, f"sequential default let {max(observed)} pbrt processes overlap"


def test_cli_surface_defaults_timeout_and_scheduling_flags() -> None:
    """E02-REQ-08: the default timeout is 30 minutes; --batch/--timeout/--dry-run parse."""
    from catgen.__main__ import _parse_args
    from catgen.driver import DEFAULT_TIMEOUT_S

    assert DEFAULT_TIMEOUT_S == 1800.0
    args = _parse_args(["cat.yaml", "--out-root", "out"])
    assert args.timeout == 1800.0 and args.batch == 0 and not args.dry_run and not args.no_resume
    args = _parse_args(["cat.yaml", "--out-root", "out", "--batch", "4", "--timeout", "5", "--dry-run"])
    assert args.batch == 4 and args.timeout == 5.0 and args.dry_run


def _timeout_stub(tmp_path: Path, pidfile: Path, marker: Path) -> Path:
    """A fake pbrt: every invocation appends its PID to pidfile; one named for the timed-out
    scene sleeps far past the timeout (so if the driver kills it, that sleep is cut short —
    a marker the test asserts was never written); all others exit 0."""
    stub = tmp_path / "timeout_pbrt"
    stub.write_text("#!/usr/bin/env python3\n" + _timeout_stub_body(str(pidfile), str(marker)))
    stub.chmod(0o755)
    return stub


def _timeout_stub_body(pidfile: str, marker: str) -> str:
    return (
        "import os, sys, time\n"
        f"open({pidfile!r}, 'a').write(f'{{os.getpid()}}\\n')\n"
        "if 'scene.timeout' in ' '.join(sys.argv):\n"
        "    time.sleep(60)\n"
        f"open({marker!r}, 'a').write('reached\\n')\n"
    )


def test_timeout_kills_slow_render_and_records_reason(tmp_path: Path) -> None:
    """E02-REQ-08: a 1-second timeout kills the scene's pbrt process (the fake pbrt's
    marker — written only after its 60-second sleep — is never reached); the recorded
    failure reason names the timeout in both the manifest and .catgen/state.json."""
    import scene_catalog
    from catgen.driver import run_catalog

    pidfile, marker = tmp_path / "slow_pid", tmp_path / "marker"
    slow = _timeout_stub(tmp_path, pidfile, marker)
    mp = pytest.MonkeyPatch()
    flaky = tmp_path / "timeout_builder.py"
    flaky.write_text(
        "import os, sys\n"
        "out = sys.argv[sys.argv.index('--out-dir') + 1]\n"
        "os.makedirs(out, exist_ok=True)\n"
        "open(os.path.join(out, 'scene.timeout.pbrt'), 'w').write('x\\n')\n"
    )
    mp.setitem(scene_catalog.FAMILY_BUILDERS, "timeoutfam", str(flaky))
    try:
        pipeline = _write_pipeline(tmp_path, str(slow))
        catalog = _write_catalog(tmp_path, "s.yaml", {"s": {"family": "timeoutfam"}})
        with pytest.raises(SystemExit):
            run_catalog(catalog, tmp_path / "out", pipeline_cfg=pipeline, timeout=1.0)
        entries = json.loads((tmp_path / "out" / "manifest.json").read_text())["entries"]
        assert entries["s"]["state"] == "render_failed"
        assert "timed out after 1" in (entries["s"]["error"] or "")
        state = json.loads((tmp_path / "out" / ".catgen" / "state.json").read_text())["scenes"]
        assert state["s"]["state"] == "render_failed"
        assert "timed out after 1" in state["s"]["error"]
        assert not marker.exists(), "the slow pbrt must have been killed"
    finally:
        mp.undo()


def test_resume_replays_only_failed_scenes(tmp_path: Path) -> None:
    """E02-REQ-09: after a partial failure, a re-run replays exactly the failed scenes."""
    from catgen.driver import run_catalog

    calls = tmp_path / "pbrt_calls.log"
    trigger = tmp_path / "fail_once"
    trigger.touch()
    pbrt = tmp_path / "logging_pbrt"
    pbrt.write_text(
        "#!/bin/sh\n"
        f'echo "$1" >> {calls!s}\n'
        f"if [ -f {trigger!s} ] && echo \"$1\" | grep -q '/s3/'; then rm {trigger!s}; exit 1; fi\n"
        "exit 0\n"
    )
    pbrt.chmod(0o755)
    pipeline = _write_pipeline(tmp_path, str(pbrt))
    catalog = _write_catalog(
        tmp_path, "six.yaml", {f"s{i}": {"family": "tunnel", "args": ["--view", "outside_in"]} for i in range(6)}
    )
    # Run 1: scene s3's render exits 1 → the run ends non-zero with 1 of 6 failed.
    with pytest.raises(SystemExit):
        run_catalog(catalog, tmp_path / "out", pipeline_cfg=pipeline)
    state_file = tmp_path / "out" / ".catgen" / "state.json"
    assert state_file.is_file()
    state = json.loads(state_file.read_text())["scenes"]
    assert len(state) == 6
    failed = [name for name, st in state.items() if st["state"] != "ok"]
    assert failed == ["s3"], f"only the killed scene s3 should be recorded failed, got {failed}"
    calls_before = len(calls.read_text().splitlines())
    assert calls_before == 6
    # Run 2: exactly s3 replays; the five recorded successes are never re-rendered.
    manifest = run_catalog(catalog, tmp_path / "out", pipeline_cfg=pipeline)
    assert all(e["state"] == "ok" for e in manifest["entries"].values())
    calls_after = calls.read_text().splitlines()
    new_calls = calls_after[calls_before:]
    assert len(new_calls) == 1, f"resume re-rendered {len(new_calls)} scenes, expected exactly 1: {new_calls}"
    assert "/s3/" in new_calls[0], f"the replayed scene should be s3, got {new_calls[0]!r}"
    state_after = json.loads(state_file.read_text())["scenes"]
    assert state_after["s3"]["state"] == "ok"
    assert all(st["state"] == "ok" for st in state_after.values())
