"""``<out-root>/manifest.json``: one run doc plus an append-only, run_utc-keyed history.

The manifest is written by catgen.driver once per catalog run; this module only
shapes the document. The top level keeps the flat single-run shape (latest run
wins, as before) for backwards compatibility and adds ``runs: {run_utc: <run
doc>}`` history: every past run's record is preserved, newest run last (key
order by generated_utc). A corrupt prior manifest is treated as no prior runs
(warning printed on stderr); a failed run appends its ``validation_errors``
record without synthesising scene entries.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from catgen.driver import EntryResult


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def build_manifest(
    catalog: Path,
    out_root: Path,
    pipeline: Path | None,
    entries: dict[str, EntryResult],
    run_utc: str | None = None,
) -> dict:
    """Assemble the per-run manifest doc: catalog provenance plus one shaped entry each."""
    run_utc = run_utc or _utc_now()
    return {
        "catalog": str(catalog),
        "pipeline": str(pipeline) if pipeline else None,
        "out_root": str(out_root),
        "run_utc": run_utc,
        "generated_utc": run_utc,
        "entries": {name: r.as_dict() for name, r in entries.items()},
    }


def build_validation_failure_manifest(
    catalog: Path,
    out_root: Path,
    pipeline: Path | None,
    errors: list[str],
    run_utc: str | None = None,
) -> dict:
    """The run doc a catalog-validation abort records: the validation error strings verbatim.

    No scene entries are synthesised — failures here abort before any entry runs.
    """
    run_utc = run_utc or _utc_now()
    return {
        "catalog": str(catalog),
        "pipeline": str(pipeline) if pipeline else None,
        "out_root": str(out_root),
        "run_utc": run_utc,
        "generated_utc": run_utc,
        "validation_errors": list(errors),
    }


def merge_prior_runs(on_disk: dict | None, run_doc: dict) -> dict:
    """Merge a fresh run doc onto the prior on-disk document: append-only ``runs`` map.

    The flat top level is exactly the LATEST run doc's keys plus ``runs`` — no
    residue of prior run keys, so the "top level = latest run" contract holds
    even for a success-after-failure sequence. ``runs`` keeps every prior
    record; run_utc keys are made unique on collision (run_utc has 1-second
    precision) by appending ``-2``, ``-3``, … to the MAP KEY only — the
    run doc's own run_utc/generated_utc values stay untouched.
    """
    prior = on_disk or {}
    prior_runs = prior.get("runs") if isinstance(prior.get("runs"), dict) else {}
    runs = dict(prior_runs)
    key = run_doc["run_utc"]
    if key in runs:
        n = 2
        while f"{key}-{n}" in runs:
            n += 1
        key = f"{key}-{n}"
    runs[key] = run_doc
    flat = dict(run_doc)
    flat["runs"] = runs
    return flat


def _load_prior_manifest(path: Path) -> dict:
    """Read the prior on-disk manifest, or {} when missing/corrupt (warning, never crash)."""
    try:
        doc = json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError) as exc:
        print(f"warning: prior manifest unreadable ({exc}); treating as no prior runs", file=sys.stderr)
        return {}
    return doc if isinstance(doc, dict) else {}


def write_manifest(out_root: Path, manifest: dict) -> Path:
    """Merge ``manifest`` onto the prior on-disk ``<out-root>/manifest.json``; return the path."""
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    path = out_root / "manifest.json"
    merged = merge_prior_runs(_load_prior_manifest(path), manifest)
    path.write_text(json.dumps(merged, indent=2) + "\n")
    return path
