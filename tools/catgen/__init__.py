"""catgen: drive a whole scene catalog unattended — validate, build every entry, render, manifest.

``python -m tools.catgen <catalog.yaml> --out-root <dir>`` (with ``--pipeline`` and/or
``--samples``, ``--dry-run``, ``--batch N``, ``--timeout SECONDS``, ``--no-resume``)
validates the catalog with scene_catalog.validate_catalog, rejects duplicate expanded
names, then drives each expanded entry through its family builder into
``<out-root>/<family>/<scene>/``, renders every scene file with the pipeline's pbrt
and writes ``<out-root>/manifest.json``. ``--dry-run`` prints the plan and writes
nothing; ``--batch N`` caps concurrent pbrt processes; ``--timeout`` kills a runaway
render; ``.catgen/state.json`` beside the out-root records per-scene outcomes so a
re-run replays only failed scenes.

Bare-name imports apply (tools modules import by bare name; ``tools.catgen.X`` is
banned by ruff): running ``python -m tools.catgen`` from the repo root requires
``PYTHONPATH=tools:.`` so both the ``tools`` package and the bare in-repo modules
resolve; the tests set env explicitly for this reason.
"""

from __future__ import annotations

from catgen.driver import EntryResult, record_failure_manifest, run_catalog
from catgen.manifest import build_manifest, build_validation_failure_manifest, merge_prior_runs, write_manifest

__all__ = [
    "EntryResult",
    "build_manifest",
    "build_validation_failure_manifest",
    "merge_prior_runs",
    "record_failure_manifest",
    "run_catalog",
    "write_manifest",
]
