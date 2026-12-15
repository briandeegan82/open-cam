"""End-to-end catgen test: drive a small MULTI-FAMILY catalog through the real patched pbrt.

Skipped when the pbrt binary is missing (set ``OPENCAM_PBRT`` to override the path, or
``OPENCAM_REQUIRE_PBRT=1`` to fail instead of skipping, as CI does). Low-sample,
small-resolution render of a fixture catalog built inside the test: every expanded
entry must end up under <out-root>/<family>/<scene>/ with the scene .pbrt, a
complete (non-empty, openable) EXR film, the E03 sidecars (``<exr-stem>_header.json``
and ``<scene>_scene_info.json``), and the manifest must record durations.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "tools") not in sys.path:
    sys.path.insert(0, str(REPO / "tools"))

PBRT = Path(os.environ.get("OPENCAM_PBRT", REPO / "third_party" / "pbrt-v4" / "build" / "pbrt"))
PBRT_TIMEOUT_S = int(os.environ.get("OPENCAM_PBRT_TIMEOUT", "600"))
XRES, YRES, SAMPLES = 48, 32, 4

if not PBRT.is_file() and os.environ.get("OPENCAM_REQUIRE_PBRT") == "1":
    raise RuntimeError(f"OPENCAM_REQUIRE_PBRT=1 but pbrt binary not found at {PBRT}")


def _tiny_multifamily_catalog(tmp: Path) -> Path:
    """Highway (offline proxies + analytic sky) + tunnel (both views) at tiny settings."""
    low = ["--xres", str(XRES), "--yres", str(YRES), "--pixelsamples", str(SAMPLES)]
    catalog = tmp / "tiny_multi.yaml"
    catalog.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "scenes": {
                    "hw_day": {
                        "family": "highway",
                        "args": [
                            "--allow-missing-assets",
                            "--proxy-cars",
                            "--sky",
                            "analytic",
                            "--sun-elevation",
                            "45",
                            *low,
                        ],
                    },
                    "tun_both": {
                        "family": "tunnel",
                        "args": ["--view", "both", *low],
                    },
                },
            },
            sort_keys=False,
        )
    )
    return catalog


@unittest.skipUnless(PBRT.is_file(), f"pbrt binary not built ({PBRT}); see docs/BUILD_PBRT.txt")
class TestCatgenPbrtEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls._tmp.name)
        catalog = _tiny_multifamily_catalog(tmp)
        pipeline = tmp / "pipeline.yaml"
        pipeline.write_text(yaml.safe_dump({"paths": {"pbrt": str(PBRT)}, "render": {"pbrt_args": []}}))
        from catgen.driver import run_catalog

        cls.manifest = run_catalog(catalog, tmp / "out", pipeline_cfg=pipeline)
        cls.out_root = tmp / "out"

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_manifest_shape_and_durations(self) -> None:
        entries = self.manifest["entries"]
        self.assertEqual(set(entries), {"hw_day", "tun_both"})
        on_disk = json.loads((self.out_root / "manifest.json").read_text())
        self.assertEqual(set(on_disk["entries"]), set(entries))
        for name, e in entries.items():
            self.assertEqual(e["state"], "ok", f"scene '{name}': {e.get('error')}")
            self.assertIsNotNone(e["duration_s"])
            self.assertGreaterEqual(e["duration_s"], 0.0)
            self.assertEqual(e["returncode"], 0)
            self.assertEqual(e["family"], "highway" if name == "hw_day" else "tunnel")
            self.assertTrue(e["scene_files"])
            self.assertTrue(all(Path(p).is_file() for p in e["scene_files"]))

    def test_scene_dirs_hold_scene_file_and_openable_exr(self) -> None:
        """E02-REQ-03/E03-REQ-01: <out-root>/<family>/<scene>/ holds the scene file, a complete
        EXR and the E03 sidecars (``<exr-stem>_header.json``, ``<scene>_scene_info.json``)."""
        from exr_multispectral import read_separate_exr_channels

        expected_scenes = {"hw_day": 1, "tun_both": 2}  # tunnel --view both: two pbrt scenes
        for name, e in self.manifest["entries"].items():
            with self.subTest(scene=name):
                scene_dirs = {Path(p).parent for p in e["scene_files"]}
                self.assertEqual(scene_dirs, {self.out_root / self.manifest["entries"][name]["family"] / name})
                self.assertEqual(len(e["scene_files"]), expected_scenes[name])
                for scene in e["scene_files"]:
                    self.assertTrue(Path(scene).is_file() and Path(scene).stat().st_size > 0, scene)
                self.assertTrue(e["exrs"], f"scene '{name}' recorded no film EXR")
                for exr in e["exrs"]:
                    path = Path(exr)
                    self.assertTrue(path.is_file() and path.stat().st_size > 0, str(path))
                    self.assertEqual(path.parent, self.out_root / e["family"] / name, str(path))
                    channels = read_separate_exr_channels(path)
                    self.assertTrue(channels, f"exr {path} opened with no channels")
                    header = path.with_name(f"{path.stem}_header.json")
                    self.assertIn(str(header), e["header_jsons"], f"scene '{name}' missing header sidecar")
                    doc = json.loads(header.read_text())
                    self.assertNotIn("error", doc, str(header))
                    self.assertIn("dataWindow", doc)
                    self.assertIn("channels", doc)
                info = Path(e["scene_info_json"])
                self.assertTrue(info.is_file(), str(info))
                self.assertEqual(info.parent, self.out_root / e["family"] / name)
                doc = json.loads(info.read_text())
                self.assertTrue({"builder_version", "flags", "pbrt_sha"} <= set(doc))


if __name__ == "__main__":
    unittest.main()
