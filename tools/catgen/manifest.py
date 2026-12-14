"""``<out-root>/manifest.json``: entry name → {family, build_cmd, render_cmd, scene_files, exrs, duration_s, state, returncode, error}.

The manifest is written by catgen.driver once per catalog run; this module only
shapes the document (generated_utc stamped at generation time, not at start).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from catgen.driver import EntryResult


def build_manifest(
    catalog: Path,
    out_root: Path,
    pipeline: Path | None,
    entries: dict[str, EntryResult],
) -> dict:
    """Assemble the manifest document: catalog provenance plus one shaped entry each."""
    return {
        "catalog": str(catalog),
        "pipeline": str(pipeline) if pipeline else None,
        "out_root": str(out_root),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "entries": {name: r.as_dict() for name, r in entries.items()},
    }


def write_manifest(out_root: Path, manifest: dict) -> Path:
    """Write ``<out-root>/manifest.json`` and return its path."""
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    path = out_root / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path
