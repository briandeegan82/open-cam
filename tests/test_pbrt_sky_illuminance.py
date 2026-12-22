"""pbrt patch "upper-hemisphere-illuminance": an image sky delivers the ``"float illuminance"`` it is given.

Stock pbrt weights each pixel of the equal-area map by 2 Pi / N sr although the map covers the whole
sphere (4 Pi), so RGB skies and the spectral-basis skies of this repo came out about twice too bright.
A white diffuse plate under the sky must reflect E / pi in luminance; a uniform sky is the control.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from exr_multispectral import spectral_buckets_from_exr, trapezoid_weights_nm
from highway_sky import equal_area_directions, write_rgb_exr
from highway_spectral_sky import write_weight_exr
from synthetic_data import REPO

PBRT = Path(os.environ.get("OPENCAM_PBRT", REPO / "third_party" / "pbrt-v4" / "build" / "pbrt"))
PBRT_TIMEOUT_S = int(os.environ.get("OPENCAM_PBRT_TIMEOUT", "600"))

if not PBRT.is_file() and os.environ.get("OPENCAM_REQUIRE_PBRT") == "1":
    raise RuntimeError(f"OPENCAM_REQUIRE_PBRT=1 but pbrt binary not found at {PBRT}")

pytestmark = pytest.mark.skipif(not PBRT.is_file(), reason=f"pbrt binary not built ({PBRT})")

E_LUX = 1000.0
CIE_Y_INTEGRAL = 106.856895  # pbrt SpectralFilm units: radiance times this


def _plate_lux(tmp: Path, light: str) -> float:
    """Illuminance on an upward-facing plate (reflectance 0.5), from its rendered luminance."""
    exr = tmp / "plate.exr"
    (tmp / "plate.pbrt").write_text(
        f"""LookAt 0 1 0  0 0 0  0 0 1
Camera "perspective" "float fov" 20
Sampler "zsobol" "integer pixelsamples" 1024
Integrator "path" "integer maxdepth" 1
Film "spectral" "integer xresolution" 16 "integer yresolution" 16 "integer nbuckets" 47
    "float lambdamin" 360 "float lambdamax" 830 "string filename" "{exr}"
PixelFilter "box" "float xradius" 0.5 "float yradius" 0.5
WorldBegin
AttributeBegin
  Rotate -90 1 0 0
  {light} "float illuminance" {E_LUX}
AttributeEnd
Material "diffuse" "spectrum reflectance" [360 0.5 830 0.5]
Shape "bilinearmesh" "point3 P" [-3 0 -3  3 0 -3  -3 0 3  3 0 3]
"""
    )
    subprocess.run([str(PBRT), "--quiet", "plate.pbrt"], check=True, cwd=tmp, timeout=PBRT_TIMEOUT_S)
    cube, nm = spectral_buckets_from_exr(exr)
    nm = np.asarray(nm, float)
    a = (nm - 568.8) * np.where(nm < 568.8, 0.0213, 0.0247)
    b = (nm - 530.9) * np.where(nm < 530.9, 0.0613, 0.0322)
    ybar = 0.821 * np.exp(-0.5 * a**2) + 0.286 * np.exp(-0.5 * b**2)  # Wyman et al. 2013
    return float(cube.mean((0, 1)) @ (trapezoid_weights_nm(nm) * ybar) / CIE_Y_INTEGRAL * np.pi / 0.5)


def _sky_shape(n: int = 64) -> np.ndarray:
    """Bright towards one side and the zenith, dark ground."""
    d = equal_area_directions(n)
    return np.where(d[..., 2] > 0, 0.3 + d[..., 2] + 0.5 * d[..., 0], 0.1)


def test_uniform_sky(tmp_path: Path) -> None:
    assert _plate_lux(tmp_path, 'LightSource "infinite"') == pytest.approx(E_LUX, rel=0.02)


@pytest.mark.parametrize("rgb", [(1.0, 1.0, 1.0), (0.3, 0.5, 1.0), (1.0, 0.5, 0.3)])
def test_rgb_image_sky(tmp_path: Path, rgb: tuple[float, float, float]) -> None:
    write_rgb_exr(tmp_path / "sky.exr", (_sky_shape()[..., None] * np.array(rgb)).astype(np.float32))
    lux = _plate_lux(tmp_path, 'LightSource "infinite" "string filename" "sky.exr"')
    assert lux == pytest.approx(E_LUX, rel=0.02)


def test_spectral_basis_sky(tmp_path: Path) -> None:
    s = _sky_shape()
    write_weight_exr(tmp_path / "sky.exr", np.stack([0.7 * s, 0.3 * s], -1).astype(np.float32))
    light = 'LightSource "infinite" "string filename" "sky.exr" "spectrum L" ["stdillum-D65" "stdillum-A"]'
    assert _plate_lux(tmp_path, light) == pytest.approx(E_LUX, rel=0.02)
