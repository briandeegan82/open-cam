"""tools/through_focus.py: focus mapping, patch/edge finding, through-focus curve summaries."""

from __future__ import annotations

import math

import lens_prescription as lp
import numpy as np
import pytest
import through_focus as tf
from scipy import ndimage


def _rows(name: str):
    from pathlib import Path

    return lp.load_lens_file(Path(__file__).resolve().parent.parent / "config" / "lenses" / name)


@pytest.mark.parametrize("lens", ["wide_22mm.dat", "dgauss.50mm.dat"])
def test_infinity_focus_is_back_focal_distance(lens):
    rows = _rows(lens)
    _efl, bfd = lp.paraxial_focal_lengths_mm(rows)
    assert tf.film_to_rear_mm(rows, 1e8) == pytest.approx(bfd, abs=1e-5)


@pytest.mark.parametrize("dz", [-50.0, -5.0, 5.0, 50.0])
def test_focus_for_dz_round_trip(dz):
    rows = _rows("wide_22mm.dat")
    s = tf.focus_for_dz(rows, 4.0, dz)
    got = (tf.film_to_rear_mm(rows, s) - tf.film_to_rear_mm(rows, 4.0)) * 1e3
    assert got == pytest.approx(dz, abs=1e-6)
    assert (s < 4.0) == (dz > 0)  # sensor further from the lens == lens focused closer


def test_focus_shift_matches_newton():
    rows = _rows("wide_22mm.dat")
    efl, bfd = lp.paraxial_focal_lengths_mm(rows)
    shift = tf.film_to_rear_mm(rows, 4.0) - bfd
    assert shift == pytest.approx(efl**2 / 4000.0, rel=0.03)  # x' = f^2 / x


def _square(h, w, cx, cy, side, th_deg, ss=4):
    yy, xx = np.mgrid[0 : h * ss, 0 : w * ss] / ss
    t = math.radians(th_deg)
    u = (xx - cx) * math.cos(t) + (yy - cy) * math.sin(t)
    v = -(xx - cx) * math.sin(t) + (yy - cy) * math.cos(t)
    m = ((abs(u) <= side / 2) & (abs(v) <= side / 2)).astype(float)
    return m.reshape(h, ss, w, ss).mean(axis=(1, 3))


def test_square_geometry_recovers_rotation_and_side():
    img = _square(160, 160, 80.3, 79.6, 100, 5.0)
    g = tf._square_geometry(img > 0.5)
    assert g["theta_deg"] == pytest.approx(5.0, abs=0.3)
    assert g["side"] == pytest.approx(100, rel=0.02)
    # _square samples pixel i over [i, i + 1), so its centres sit ~0.4 px from pbrt-style pixel centres
    assert (g["cx"], g["cy"]) == pytest.approx((80.3 - 0.375, 79.6 - 0.375), abs=0.3)


def test_edge_rois_label_tangential_and_sagittal():
    cfg = {"xres": 9708, "yres": 6472, "roi": {"across_px": 40, "along_fraction": 0.6}}
    crop = 0.15 + 0.45 * _square(400, 400, 200, 200, 200, 5.0)
    box = [1000, 3036, 1400, 3436]  # left of centre on the horizontal axis
    rois = tf.edge_rois(crop, box, cfg)
    kinds = sorted(r["kind"] for r in rois)
    assert kinds == ["sagittal", "sagittal", "tangential", "tangential"]
    for r in rois:
        assert r["vertical"] == (r["kind"] == "tangential")
        x0, y0, _x1, _y1 = r["roi"]
        assert x0 % 2 == 0 and y0 % 2 == 0


def test_sfr_on_rois_tracks_blur():
    cfg = {"xres": 9708, "yres": 6472, "roi": {"across_px": 40, "along_fraction": 0.6}}
    base = 0.15 + 0.45 * _square(400, 400, 200, 200, 200, 5.0)
    rois = tf.edge_rois(base, [4654, 3036, 5054, 3436], cfg)
    m = [tf._sfr_metrics(ndimage.gaussian_filter(base, s)[r["roi"][1]:r["roi"][3], r["roi"][0]:r["roi"][2]],
                         r["vertical"], 3.0)["mtf50_lpmm"] for s in (0.6, 1.5) for r in rois[:1]]  # fmt: skip
    assert m[0] > m[1] > 0


def test_best_focus_and_dof_on_gaussian_curve():
    dz = np.arange(-50.0, 50.1, 5.0)
    y = 0.8 * np.exp(-0.5 * ((dz - 3.0) / 12.0) ** 2)
    bf = tf.best_focus(dz, y)
    assert bf["best_dz_um"] == pytest.approx(3.0, abs=0.5)
    assert bf["peak"] == pytest.approx(0.8, abs=0.01)
    assert bf["dof50_um"] == pytest.approx(2 * 12.0 * math.sqrt(2 * math.log(2)), rel=0.05)


def test_converge_dz_uses_peak_normalisation():
    dz = np.arange(-50.0, 50.1, 5.0)
    b = np.exp(-0.5 * (dz / 12.0) ** 2)
    a = 0.7 * np.exp(-0.5 * (dz / 13.0) ** 2)
    lo, hi = tf.converge_dz(dz, a, b, 0.05, 0.0)
    assert 15.0 <= lo <= 45.0 and lo == hi


def test_locate_chart_squares_match_full_resolution_world_size():
    cfg = {**tf.DEFAULTS, "chart_args": ["--square-px", "160"]}
    args = tf._locate_chart_args(cfg)
    assert args[-2] == "--square-px"
    loc = cfg["locate"]
    # side in mm on the film = square_px * pitch, identical at both resolutions
    full_mm = 160 * 35.0 / math.hypot(cfg["xres"], cfg["yres"])
    loc_mm = float(args[-1]) * 35.0 / math.hypot(loc["xres"], loc["yres"])
    assert abs(loc_mm - full_mm) < 1e-9
    assert tf._locate_chart_args({**tf.DEFAULTS})[-1].startswith("24.9")


def test_find_squares_on_vignetted_noisy_frame():
    # small squares (a tiny share of the frame) on a background with strong cos^4-like falloff
    h, w = 400, 600
    yy, xx = np.mgrid[0:h, 0:w]
    r2 = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / (0.5 * math.hypot(w, h)) ** 2
    illum = 1.0 / (1.0 + r2) ** 2
    refl = np.full((h, w), 0.15)
    centres = [(300.0, 200.0), (150.0, 200.0), (30.0, 200.0)]
    for cx, cy in centres:
        refl = np.maximum(refl, 0.6 * _square(h, w, cx, cy, 14, 5.0))
    img = refl * illum * (1 + 0.1 * np.random.default_rng(0).standard_normal((h, w)))
    found = sorted(tf.find_squares(img, 3, 14.0), key=lambda s: -s["cx"])
    for sq, (cx, cy) in zip(found, centres):
        assert abs(sq["cx"] - cx) < 1.5 and abs(sq["cy"] - cy) < 1.5
        assert 12 < sq["side"] < 18
