<!-- bmad:context -->
<!-- Verified 2026-12-15 against 22e9d9e. Managed by bmad-project-context; edits inside this block are replaced on refresh. Keep anything you want preserved outside the markers. -->

## open-cam

Physically motivated camera simulation pipeline. Python tools (tools/, gui/) orchestrate PBRT spectral/RGB rendering, sensor forward model, EMVA noise + CFA, and preview generation. The web studio lives in gui/studio_web/. Planning and technical docs are in docs/.

## Policy

- Never commit generated artifacts: `out/`, `scenes/generated/`, `scenes/assets/`.
- Always build pbrt via `tools/build_pbrt.sh`, never a direct cmake or stock build — the open-cam patches (third_party/patches/*.patch) are required and only this script applies them.
- Import tools modules by bare name: `from camera_model import ...`; `tools.camera_model` is banned by ruff.

## Where things are

- Pipeline entry: `tools/run_pipeline.py` — reads `config/pipeline.yaml`.
- Camera model config (exactly one): `paths.camera_model_name` or `paths.camera_model_config`.
- Configs: camera recipes (`config/camera_recipes/`), lens models (`config/lens_models/`), sensor models (`config/sensor_models/`).
- GUI Python package: `gui/opencam_gui/` (dearpygui desktop apps, fastapi studio server). CLI entry: `opencam-gui`. Studio entry: `opencam-studio`.
- GUI studio web interface: `gui/studio_web/` (TypeScript/Vite, Node 22). Bundle lives in `gui/opencam_gui/studio/static/` — it is committed and checked on CI.
- Tests: `tests/` (pipeline), `gui/tests/` (GUI and studio).
- Deep dives: docs/HIGHWAY_SCENES.md, docs/IQ_LAB.md, docs/STUDIO.md, docs/BUILD_PBRT.txt.

## Running and verifying

- Python 3.10+ — use `venv/bin/python`, not system `python3`.
- `venv/bin/python -m pytest tests -q` (CI adds `-n auto --dist loadfile --timeout=900 --durations=15`).
- GUI tests: `(cd gui && ../venv/bin/python -m pytest -q)`.
- Real render tests need pbrt built: `OPENCAM_REQUIRE_PBRT=1 venv/bin/python -m pytest tests/test_pbrt_e2e.py tests/test_pbrt_full_pipeline.py -v` (skipped silently unless the binary exists).
- Lint + format (CI runs only on Python 3.12): `venv/bin/ruff check . && venv/bin/ruff format --check .` (excludes third_party, out, scenes/generated via pyproject.toml).
- Pipeline dry-run: `venv/bin/python tools/run_pipeline.py --config config/pipeline.yaml --dry-run`.
- Studio: `venv/bin/pip install -e gui && venv/bin/opencam-studio`.
- Studio web bundle (must be in sync): `(cd gui/studio_web && npm ci && npm run build)` — CI rejects if the committed bundle under `gui/studio_web/../../gui/opencam_gui/studio/static/` differs from source.

## Known pitfalls

- PBRT binary must be built before render tests; pbrt stage tests skip silently unless the binary exists (or OPENCAM_REQUIRE_PBRT=1 forces failure).
- After pulling patches, re-run `tools/build_pbrt.sh` to rebuild — stale binaries produce incorrect renders and agents miss the patch dependency.
- A bmad-build(-auto) plan's frontmatter `ticket:` must be the ticket tree's entry id exactly as `tickets.py find` reports it (e.g. `1`) — never the story file's stem, never the ref. The stem form fails bmad-loop's verify gate ("names ticket ... expected ..."), burning a dev attempt and deferring the story.

<!-- /bmad:context -->
