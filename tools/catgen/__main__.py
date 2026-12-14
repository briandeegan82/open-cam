"""``python -m tools.catgen`` — drive a whole scene catalog: validate, build, render, manifest."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from catgen.driver import REPO, run_catalog


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="python -m tools.catgen",
        description=(
            "Build and render every expanded scene of a scene catalog, sequentially. "
            "`--samples` overrides the builder's --pixelsamples (pbrt itself has no such flag)."
        ),
    )
    ap.add_argument("catalog", type=Path, help="Catalog YAML (schema 1; see tools/scene_catalog.py).")
    ap.add_argument(
        "--out-root",
        type=Path,
        required=True,
        help="Output root: scenes land under <out-root>/<family>/<scene>/, manifest at <out-root>/manifest.json.",
    )
    ap.add_argument("--pipeline", type=Path, default=None, help="Pipeline YAML (default: config/pipeline.yaml).")
    ap.add_argument(
        "--samples", type=int, default=None, help="Override render samples via the builder's --pixelsamples."
    )
    ap.add_argument(
        "--builder-arg",
        action="append",
        default=[],
        metavar="TOKEN",
        help="Extra argv token appended to every family builder's command (repeatable).",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else list(argv))
    if not args.catalog.is_file():
        print(f"error: catalog file not found: {args.catalog}", file=sys.stderr)
        return 2
    run_catalog(
        args.catalog,
        Path(args.out_root),
        repo=REPO,
        pipeline_cfg=args.pipeline,
        samples=args.samples,
        builder_arg=args.builder_arg,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
