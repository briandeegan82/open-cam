#!/usr/bin/env python3
"""Through-focus A/B study: sweep the sensor plane, score slanted-edge MTF, compare two recipes.

Built for the fidelity check in ``docs/THROUGH_FOCUS.md`` (recipes ``study_tf_wide22_f28_A``,
geometric + traced-pupil diffraction, and ``study_tf_wide22_f28_B``, geometric only) on the chart
from ``tools/build_through_focus_chart.py``, but any two realistic-lens recipes that share the same
pbrt optics (lens file + stop) work: both arms are scored from the *same* pbrt renders, and only
the post-render steps of each recipe differ.

Stages (each reads the previous stage's files in ``--study-dir``)::

    plan     sensor offsets dz -> pbrt focus distances (pbrt's own thick-lens focusing)
    locate   one low-res full frame -> where each patch lands -> full-res crop windows
    render   per dz, per patch, per seed: pbrt --cropwindow at 3.0 um film pixels
    process  per render and arm: post_psf (arm A: lens_diffraction) -> per-channel electrons
    score    slanted-edge SFR per edge / channel / sampling (pre-CFA and RGGB planes), clean
             and with sensor noise; one CSV row per measurement
    report   best focus, depth of focus, A-B gap, convergence defocus; figures + summary.md

How focus is swept
------------------
pbrt's ``RealisticCamera`` focuses by moving the whole lens relative to the film
(``FocusThickLens``). With the chart fixed at ``s_o`` and the lens focused at ``s_f``, the film is
displaced from the chart's image by ``dz = t(s_f) - t(s_o)``, where ``t`` is pbrt's film-to-rear-
element distance. ``dz > 0``: sensor further from the lens than best (paraxial) focus. ``plan``
reproduces ``FocusThickLens`` from a paraxial trace of the lens file and inverts it for a dz grid.
This is unit focusing, so magnification "breathes" by ~dz/v (< 0.25 % at +-50 um) -- irrelevant to
MTF. Best focus *measured* from the curves will differ from dz = 0 by the lens' spherical
aberration and the per-channel longitudinal colour; that difference is a result, not an error.

Electrons and noise
-------------------
``process`` uses the repo's radiometric chain (``pbrt_spectral_exr_to_electrons.
spectral_radiance_to_electrons``) for QE x IRCF integration per R/G/B channel, keeping the full
3.0 um grid (no CFA yet). Absolute exposure is irrelevant to MTF, so ``score`` sets one global
exposure (centre patch, bright side, G, reference step = target fraction of full well) and keeps it
for every dz and both arms. The noisy pass then applies Poisson shot noise, read noise, gain
quantisation and full-well clipping with the recipe's EMVA values -- the only sensor-noise terms
the study sensor (``study_tf_3um``) leaves enabled (PRNU/DSNU/FPN/defects are off there).

    venv/bin/python tools/through_focus.py all --study-dir out/through_focus/fidelity_v1
    venv/bin/python tools/through_focus.py render --study-dir ... --dry-run   # print pbrt commands
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
TOOLS = REPO / "tools"
sys.path.insert(0, str(TOOLS))

import lens_prescription as lp  # noqa: E402
from camera_model import load_camera_model  # noqa: E402

FILM_DIAGONAL_MM = 35.0  # pbrt-v4 RealisticCamera default
CROP_ALIGN = 4  # crop origins on multiples of 4: RGGB phase identical in every crop
RGGB_PLANES = {"R": (0, 0, 0), "Gr": (0, 1, 1), "Gb": (1, 0, 1), "B": (1, 1, 2)}  # (row, col, rgb idx)
CHANNEL_NAMES = ("R", "G", "B")

DEFAULTS = {
    "recipes": {"A": "study_tf_wide22_f28_A", "B": "study_tf_wide22_f28_B"},
    "cam_dist_m": 4.0,
    "dz_um": {"start": -50.0, "stop": 50.0, "step": 5.0},
    "xres": 9708,
    "yres": 6472,
    "spp": 1024,
    "seeds": [0, 1],
    "locate": {"xres": 1213, "yres": 809, "spp": 16},
    "crop_margin_px": 96,
    "chart_args": [],
    "pbrt_args": [],
    "spectral_nbuckets": 64,
    "roi": {"across_px": 40, "along_fraction": 0.6},
    "noise": {"trials": 8, "target_fullwell_fraction": 0.7, "seed": 1000},
    "metric": "mtf_83lpmm",
    "dof_fixed_threshold": 0.3,
    "converge_rel_tol": 0.05,
}


# ============================================================================ focus mapping
def _eta(e: float) -> float:
    return 1.0 if e == 0.0 else float(e)


def _surfaces_lens_space(rows, t_last: float) -> list[tuple[float, float, float]]:
    """(z_vertex, radius, n_after) front->back in pbrt lens space (film at z=0, scene at -z)."""
    thick = [float(r[1]) for r in rows]
    thick[-1] = float(t_last)
    out, z = [], 0.0
    zs = []
    for t in reversed(thick):
        z -= t
        zs.append(z)
    zs = list(reversed(zs))
    for (radius, _t, eta, _ap), zv in zip(rows, zs, strict=True):
        out.append((zv, float(radius), _eta(eta)))
    return out


def _paraxial(surfs: list[tuple[float, float, float]], h: float) -> tuple[float, float, float]:
    """Trace a ray parallel to the axis at height h in +z through surfs; returns (z_last, y, u)."""
    n, y, u = 1.0, h, 0.0
    z_prev = surfs[0][0]
    for zv, radius, n2 in surfs:
        y += u * (zv - z_prev)
        z_prev = zv
        power = 0.0 if radius == 0.0 else (n2 - n) / radius
        u = (n * u - y * power) / n2
        n = n2
    return z_prev, y, u


def cardinal_points(rows, t_last: float = 0.0, h: float = 1e-3) -> tuple[float, float, float, float]:
    """(pz0, fz0, pz1, fz1) as pbrt's ComputeThickLensApproximation, in mm, lens space."""
    fwd = _surfaces_lens_space(rows, t_last)
    z, y, u = _paraxial(fwd, h)
    fz0 = z - y / u
    pz0 = z + (h - y) / u
    # Rays from the film side: mirror z, reverse order, flip radii, swap media.
    rev = []
    for i in range(len(fwd) - 1, -1, -1):
        zv, radius, _n_after = fwd[i]
        n_before = fwd[i - 1][2] if i > 0 else 1.0
        rev.append((-zv, -radius, n_before))
    z, y, u = _paraxial(rev, h)
    fz1 = -(z - y / u)
    pz1 = -(z + (h - y) / u)
    return pz0, fz0, pz1, fz1


def film_to_rear_mm(rows, focus_m: float) -> float:
    """pbrt FocusThickLens: rear-element-to-film thickness for a focus distance (scene metres)."""
    t_last = float(rows[-1][1])
    pz0, fz0, pz1, _fz1 = cardinal_points(rows, t_last)
    f = fz0 - pz0
    z = -focus_m * 1000.0
    c = (pz1 - z - pz0) * (pz1 - z - 4 * f - pz0)
    if c <= 0:
        raise ValueError(f"focus distance {focus_m} m is too close for this lens")
    delta = 0.5 * (pz1 - z + pz0 - math.sqrt(c))
    return t_last + delta


def focus_for_dz(rows, object_m: float, dz_um: float) -> float:
    """Focus distance (m) that puts the film dz_um behind (+) / in front of (-) the object's image."""
    from scipy.optimize import brentq

    t0 = film_to_rear_mm(rows, object_m)
    target = t0 + dz_um * 1e-3
    if abs(dz_um) < 1e-9:
        return object_m

    def g(s):
        return film_to_rear_mm(rows, s) - target

    lo, hi = (object_m, 1e7) if dz_um < 0 else (None, object_m)
    if dz_um > 0:  # closer focus: search down to just beyond the closest valid distance
        lo = object_m
        while g(lo) < 0:
            lo *= 0.7
            if lo < 0.05:
                raise ValueError(f"dz {dz_um} um needs a focus distance below 5 cm")
    if dz_um < 0 and g(hi) > 0:
        raise ValueError(f"dz {dz_um} um is beyond infinity focus for object at {object_m} m")
    return float(brentq(g, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=200))


# ============================================================================ helpers
def _load_cfg(study: Path, *need: str) -> dict:
    p = study / "study.json"
    cfg = json.loads(p.read_text()) if p.exists() else {}
    stage = {"steps": "plan", "patches": "locate"}
    for k in need:
        if k not in cfg:
            raise SystemExit(f"{p}: no '{k}' yet; run the '{stage[k]}' stage first")
    return cfg


def _save(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


def _recipe(name: str) -> dict:
    return load_camera_model(REPO / "config" / "camera_recipes" / f"{name}.yaml")


def _optics_key(model: dict) -> tuple:
    lens = model["lens"]
    return (
        str(lens.get("camera")),
        str(lens.get("realistic_lensfile")),
        float(lens.get("realistic_aperture_diameter_mm") or 0.0),
        bool(lens.get("dispersion_split", False)),
        lens.get("dispersion", True) is not False,
    )


def _pbrt_bin() -> Path:
    from _repo import pbrt_path

    return Path(pbrt_path())


def _run(cmd: list[str], dry: bool, cwd: Path | None = None) -> None:
    print("$", " ".join(str(c) for c in cmd), flush=True)
    if not dry:
        subprocess.run([str(c) for c in cmd], check=True, cwd=str(cwd) if cwd else None)


def _dz_tag(dz: float) -> str:
    return f"dz{dz:+06.1f}".replace(".", "p")


def _chart_cmd(cfg: dict, lens: dict, out_dir: Path, name: str, focus_m: float, xres: int, yres: int, spp: int,
               film_output: Path) -> list[str]:  # fmt: skip
    cmd = [
        sys.executable, str(TOOLS / "build_through_focus_chart.py"),
        "--out-dir", str(out_dir), "--name", name,
        "--cam-dist", f"{cfg['cam_dist_m']:.9g}", "--focus-distance", f"{focus_m:.12g}",
        "--lensfile", str(lens["realistic_lensfile"]),
        "--aperture-diameter-mm", f"{float(lens['realistic_aperture_diameter_mm']):.9g}",
        "--xres", str(xres), "--yres", str(yres), "--pixelsamples", str(spp),
        "--spectral-nbuckets", str(cfg["spectral_nbuckets"]),
        "--film-output", str(film_output),
    ]  # fmt: skip
    if lens.get("dispersion") is False:
        cmd.append("--no-lens-dispersion")
    elif lens.get("dispersion_split"):
        cmd.append("--lens-dispersion-split")
    return cmd + list(cfg.get("chart_args", []))


# ============================================================================ plan
def cmd_plan(args) -> None:
    study = args.study_dir
    cfg = {**copy.deepcopy(DEFAULTS), **_load_cfg(study)}
    if args.recipe_a:
        cfg["recipes"]["A"] = args.recipe_a
    if args.recipe_b:
        cfg["recipes"]["B"] = args.recipe_b
    models = {k: _recipe(v) for k, v in cfg["recipes"].items()}
    if _optics_key(models["A"]) != _optics_key(models["B"]):
        raise SystemExit(f"A and B must share pbrt optics to share renders: {_optics_key(models['A'])} vs "
                         f"{_optics_key(models['B'])}")  # fmt: skip
    lens = models["A"]["lens"]
    if str(lens.get("camera")) != "realistic":
        raise SystemExit("through_focus.py needs realistic-lens recipes")
    rows = lp.load_lens_file(REPO / lens["realistic_lensfile"])
    efl, bfd = lp.paraxial_focal_lengths_mm(rows)
    d = cfg["dz_um"]
    n = int(round((d["stop"] - d["start"]) / d["step"])) + 1
    grid = [round(d["start"] + i * d["step"], 6) for i in range(n)]
    s_o = float(cfg["cam_dist_m"])
    t0 = film_to_rear_mm(rows, s_o)
    steps = []
    for dz in grid:
        s_f = focus_for_dz(rows, s_o, dz)
        steps.append({"dz_um": dz, "tag": _dz_tag(dz), "focus_distance_m": s_f,
                      "film_to_rear_mm": film_to_rear_mm(rows, s_f)})  # fmt: skip
    pitch = FILM_DIAGONAL_MM / math.hypot(cfg["xres"], cfg["yres"]) * 1000
    pix = models["B"]["sensor"]["pixel_pitch_um"]
    if abs(pitch - float(pix)) > 0.01:
        raise SystemExit(f"film pitch {pitch:.4f} um != sensor pixel_pitch_um {pix}; fix xres/yres")
    cfg["optics"] = {"lensfile": lens["realistic_lensfile"], "efl_mm": efl, "bfd_mm": bfd,
                     "aperture_diameter_mm": float(lens["realistic_aperture_diameter_mm"]),
                     "traced_f_number": lp.traced_f_number(str(REPO / lens["realistic_lensfile"]),
                                                           float(lens["realistic_aperture_diameter_mm"])),
                     "film_to_rear_at_object_mm": t0, "film_pitch_um": pitch}  # fmt: skip
    cfg["steps"] = steps
    _save(study / "study.json", cfg)
    print(f"{len(steps)} steps, dz {grid[0]:+g}..{grid[-1]:+g} um; focus {steps[0]['focus_distance_m']:.4f}.."
          f"{steps[-1]['focus_distance_m']:.4f} m; film pitch {pitch:.4f} um -> {study / 'study.json'}")  # fmt: skip


# ============================================================================ locate
def _square_geometry(mask: np.ndarray) -> dict:
    """Centre, side and orientation (deg, in [0, 90)) of one bright square from its mask."""
    ys, xs = np.nonzero(mask)
    cy, cx = ys.mean(), xs.mean()
    px, py = xs - cx, ys - cy
    best = None
    for th in np.arange(0.0, 90.0, 0.05):
        t = math.radians(th)
        u = px * math.cos(t) + py * math.sin(t)
        v = -px * math.sin(t) + py * math.cos(t)
        ext = (u.max() - u.min()) * (v.max() - v.min())
        if best is None or ext < best[0]:
            best = (ext, th)
    return {"cx": float(cx), "cy": float(cy), "side": float(math.sqrt(mask.sum())), "theta_deg": float(best[1])}


def _luminance_from_exr(path: Path) -> np.ndarray:
    from exr_multispectral import read_separate_exr_channels

    ch = read_separate_exr_channels(path)
    if all(k in ch for k in ("R", "G", "B")):
        return (ch["R"] + ch["G"] + ch["B"]).astype(np.float64)
    s0 = [v for k, v in ch.items() if k.startswith("S0.")]
    return np.sum(s0, axis=0, dtype=np.float64)


def _locate_chart_args(cfg: dict) -> list[str]:
    """chart_args for the locate frame, with --square-px rescaled to the locate pixel pitch.

    build_through_focus_chart.py sizes the squares in film pixels, so the same --square-px at the
    locate resolution would give squares (xres / locate xres) times larger in the world than the
    ones the full-resolution renders see. Rescaling keeps the locate chart identical to them.
    """
    args = list(cfg.get("chart_args", []))
    square_px = 200.0
    for i, a in enumerate(args):
        if a == "--square-px" and i + 1 < len(args):
            square_px = float(args[i + 1])
        elif a.startswith("--square-px="):
            square_px = float(a.split("=", 1)[1])
    loc = cfg["locate"]
    scale = math.hypot(cfg["xres"], cfg["yres"]) / math.hypot(loc["xres"], loc["yres"])  # locate pitch / full pitch
    return args + ["--square-px", f"{square_px / scale:.9g}"]  # last occurrence wins in argparse


def find_squares(img: np.ndarray, n_expected: int, side_px: float | None = None) -> list[dict]:
    """The n_expected largest bright squares. The squares cover a tiny share of the frame and the
    background falls off with vignetting, so threshold against a local background (median over a
    window several squares wide, on a block-averaged copy for speed and noise) rather than global
    percentiles."""
    from scipy import ndimage

    side = float(side_px) if side_px else 0.02 * max(img.shape)
    H, W = img.shape
    f = max(1, int(side / 5))
    hs, ws = H // f, W // f
    small = img[: hs * f, : ws * f].reshape(hs, f, ws, f).mean(axis=(1, 3))
    bg_small = ndimage.median_filter(small, size=int(4 * side / f) | 1, mode="nearest")
    bg = np.pad(np.repeat(np.repeat(bg_small, f, axis=0), f, axis=1), ((0, H - hs * f), (0, W - ws * f)), mode="edge")
    ratio = ndimage.gaussian_filter(img, 0.7) / np.maximum(bg, 1e-6 * max(float(img.max()), 1e-30))
    lab, n = ndimage.label(ratio > 2.0)  # chart contrast is 4:1
    if n == 0:
        raise ValueError("no bright patches found")
    sizes = ndimage.sum(np.ones_like(img), lab, index=np.arange(1, n + 1))
    keep = np.argsort(sizes)[::-1][:n_expected] + 1
    out = [_square_geometry(lab == k) for k in keep]
    return out


def cmd_locate(args) -> None:
    study = args.study_dir
    cfg = _load_cfg(study, "steps")
    lens = _recipe(cfg["recipes"]["B"])["lens"]
    loc = cfg["locate"]
    work = study / "locate"
    exr = (args.exr or work / "locate.exr").resolve()
    name = "locate_chart"
    if args.exr is None:
        work.mkdir(parents=True, exist_ok=True)
        loc_cfg = {**cfg, "chart_args": _locate_chart_args(cfg)}
        _run(_chart_cmd(loc_cfg, lens, work, name, cfg["cam_dist_m"], loc["xres"], loc["yres"], loc["spp"], exr),
             args.dry_run)  # fmt: skip
        _run(
            [_pbrt_bin(), "--quiet", *cfg.get("pbrt_args", []), "--outfile", exr, work / f"{name}.pbrt"],
            args.dry_run,
            work,
        )
        if args.dry_run:
            return
    chart = json.loads((work / f"{name}.json").read_text()) if (work / f"{name}.json").exists() else None
    img = _luminance_from_exr(exr)
    n_exp = len(chart["patches"]) if chart else int(args.n_patches)
    side_loc = float(chart["patches"][0]["side_px_nominal"]) if chart else None
    squares = find_squares(img, n_exp, side_loc)
    H, W = img.shape
    sx, sy = cfg["xres"] / W, cfg["yres"] / H
    half_diag_px = 0.5 * math.hypot(cfg["xres"], cfg["yres"])
    patches = []
    for sq in squares:
        cx, cy = (sq["cx"] + 0.5) * sx - 0.5, (sq["cy"] + 0.5) * sy - 0.5
        r = math.hypot(cx - (cfg["xres"] - 1) / 2, cy - (cfg["yres"] - 1) / 2)
        half = 0.5 * sq["side"] * sx * (abs(math.cos(math.radians(sq["theta_deg"]))) +
                                         abs(math.sin(math.radians(sq["theta_deg"])))) * 1.05  # fmt: skip
        m = cfg["crop_margin_px"]
        x0 = int(math.floor((cx - half - m) / CROP_ALIGN) * CROP_ALIGN)
        y0 = int(math.floor((cy - half - m) / CROP_ALIGN) * CROP_ALIGN)
        x1 = int(math.ceil((cx + half + m) / CROP_ALIGN) * CROP_ALIGN)
        y1 = int(math.ceil((cy + half + m) / CROP_ALIGN) * CROP_ALIGN)
        clipped = x0 < 0 or y0 < 0 or x1 > cfg["xres"] or y1 > cfg["yres"]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(cfg["xres"], x1), min(cfg["yres"], y1)
        patches.append({"field_measured": r / half_diag_px, "centre_px": [cx, cy], "box": [x0, y0, x1, y1],
                        "side_px_estimate": sq["side"] * sx, "clipped_by_frame": clipped})  # fmt: skip
    patches.sort(key=lambda p: p["field_measured"])
    for i, p in enumerate(patches):
        p["id"] = f"p{i}_f{int(round(p['field_measured'] * 100)):03d}"
        if chart:
            p["field_nominal"] = sorted(q["field_fraction_nominal"] for q in chart["patches"])[i]
        if p["clipped_by_frame"]:
            print(
                f"warning: {p['id']} crop window clipped by the frame edge; check its outer edge ROIs", file=sys.stderr
            )
    cfg["patches"] = patches
    _save(study / "study.json", cfg)
    for p in patches:
        print(f"{p['id']}: field {p['field_measured']:.3f} (nominal {p.get('field_nominal')}), box {p['box']}")


# ============================================================================ render
def _cropwindow(box: list[int], xres: int, yres: int) -> str:
    x0, y0, x1, y1 = box
    # pbrt's crop pixels are ceil(res * window): a quarter pixel below each edge rounds to it exactly
    return ",".join(f"{(v - 0.25) / r:.9f}" for v, r in ((x0, xres), (x1, xres), (y0, yres), (y1, yres)))


def cmd_render(args) -> None:
    study = args.study_dir
    cfg = _load_cfg(study, "steps", "patches")
    lens = _recipe(cfg["recipes"]["B"])["lens"]
    pbrt = _pbrt_bin()
    for st in cfg["steps"]:
        if args.only_dz is not None and not any(abs(st["dz_um"] - d) < 1e-6 for d in args.only_dz):
            continue
        sdir = study / "renders" / st["tag"]
        sdir.mkdir(parents=True, exist_ok=True)
        name = "chart"
        _run(_chart_cmd(cfg, lens, sdir, name, st["focus_distance_m"], cfg["xres"], cfg["yres"], cfg["spp"],
                        sdir / "unused_full_frame.exr"), args.dry_run)  # fmt: skip
        for p in cfg["patches"]:
            for seed in cfg["seeds"]:
                out = sdir / f"{p['id']}_s{seed}.exr"
                if out.exists() and not args.force:
                    continue
                _run([pbrt, "--quiet", *cfg.get("pbrt_args", []), "--seed", seed, "--spp", cfg["spp"],
                      "--cropwindow", _cropwindow(p["box"], cfg["xres"], cfg["yres"]), "--outfile", out,
                      sdir / f"{name}.pbrt"], args.dry_run, sdir)  # fmt: skip


# ============================================================================ process
def _post_psf(exr: Path, model: dict, focus_m: float, out: Path, dry: bool) -> Path:
    post = model["lens"].get("post_psf") or {}
    if not post.get("enabled", False):
        return exr
    if str(post.get("mode")) != "lens_diffraction":
        raise SystemExit(f"post_psf mode {post.get('mode')!r} is not applied to realistic renders")
    ld = post.get("lens_diffraction") or {}
    if str(ld.get("combine", "diffraction_only")) != "diffraction_only":
        raise SystemExit("realistic renders take combine: diffraction_only only")
    lens = model["lens"]
    cmd = [sys.executable, str(TOOLS / "lens_diffraction_psf.py"), "--exr-in", exr, "--exr-out", out,
           "--lensfile", REPO / lens["realistic_lensfile"],
           "--aperture-diameter-mm", f"{float(lens['realistic_aperture_diameter_mm']):.9g}",
           "--focus-distance-m", f"{focus_m:.12g}", "--combine", "diffraction_only",
           "--tile-grid", *[str(v) for v in ld.get("tile_grid", (9, 7))],
           "--pupil-samples", str(ld.get("pupil_samples", 97))]  # fmt: skip
    if ld.get("pixel_pitch_um") is not None:
        cmd += ["--pixel-pitch-um", f"{float(ld['pixel_pitch_um']):.9g}"]
    elif ld.get("film_diagonal_mm") is not None:
        cmd += ["--film-diagonal-mm", f"{float(ld['film_diagonal_mm']):.9g}"]
    _run(cmd, dry)
    return out


def electrons_rgb(exr: Path, model: dict, focus_m: float) -> np.ndarray:
    from exr_multispectral import spectral_buckets_from_exr
    from pbrt_spectral_exr_to_electrons import spectral_radiance_to_electrons

    L, lam = spectral_buckets_from_exr(exr)
    e, _meta = spectral_radiance_to_electrons(
        L, lam, repo=REPO, sensor=model["sensor"], model=model["sensor_forward"]["model"], lens_cfg=model["lens"],
        scene={"exr_quantity": "irradiance", "focus_distance_m": focus_m}, tag="through_focus",
    )  # fmt: skip
    return e.astype(np.float32)


def cmd_process(args) -> None:
    study = args.study_dir
    cfg = _load_cfg(study, "steps", "patches")
    models = {k: _recipe(v) for k, v in cfg["recipes"].items()}
    for st in cfg["steps"]:
        sdir = study / "renders" / st["tag"]
        if not sdir.is_dir() and not args.dry_run:
            continue  # step not rendered (e.g. render --only-dz)
        for p in cfg["patches"]:
            for seed in cfg["seeds"]:
                exr = sdir / f"{p['id']}_s{seed}.exr"
                for arm, model in models.items():
                    out = study / "electrons" / arm / st["tag"] / f"{p['id']}_s{seed}.npz"
                    if out.exists() and not args.force:
                        continue
                    if not exr.exists() and not args.dry_run:
                        print(f"missing render {exr}; skipped", file=sys.stderr)
                        continue
                    tmp = out.with_suffix(".psf.exr")
                    out.parent.mkdir(parents=True, exist_ok=True)
                    src = _post_psf(exr, model, st["focus_distance_m"], tmp, args.dry_run)
                    if args.dry_run:
                        continue
                    e = electrons_rgb(src, model, st["focus_distance_m"])
                    np.savez_compressed(out, e_rgb=e, box=np.array(p["box"]))
                    if src != exr:
                        tmp.unlink(missing_ok=True)
                print(f"{st['tag']} {p['id']} s{seed}: done", flush=True)


# ============================================================================ score
def edge_rois(e_g: np.ndarray, box: list[int], cfg: dict) -> list[dict]:
    """Four edge ROIs (crop coords) of the square in a reference G-channel crop, labelled by type."""
    lo, hi = np.percentile(e_g, [5, 99.5])
    from scipy import ndimage

    lab, n = ndimage.label(e_g > 0.5 * (lo + hi))
    if n == 0:
        raise ValueError("no square in reference crop")
    sizes = ndimage.sum(np.ones_like(e_g), lab, index=np.arange(1, n + 1))
    sq = _square_geometry(lab == (int(np.argmax(sizes)) + 1))
    xres, yres = cfg["xres"], cfg["yres"]
    gx, gy = box[0] + sq["cx"], box[1] + sq["cy"]
    rvec = np.array([gx - (xres - 1) / 2, gy - (yres - 1) / 2])
    rnorm = float(np.linalg.norm(rvec))
    across = int(cfg["roi"]["across_px"])
    along = int(round(cfg["roi"]["along_fraction"] * sq["side"] / 2))
    rois = []
    for k in range(4):
        th = math.radians(sq["theta_deg"] + 90 * k)
        nvec = np.array([math.cos(th), math.sin(th)])
        mx, my = sq["cx"] + nvec[0] * sq["side"] / 2, sq["cy"] + nvec[1] * sq["side"] / 2
        vertical = abs(nvec[0]) >= abs(nvec[1])  # normal along x -> near-vertical edge
        if vertical:
            x0, x1, y0, y1 = mx - across, mx + across, my - along, my + along
        else:
            x0, x1, y0, y1 = mx - along, mx + along, my - across, my + across
        x0, y0 = int(round(x0)) // 2 * 2, int(round(y0)) // 2 * 2  # even: same RGGB phase as the crop
        x1, y1 = x0 + (int(round(x1)) - x0) // 2 * 2, y0 + (int(round(y1)) - y0) // 2 * 2
        if x0 < 0 or y0 < 0 or x1 > e_g.shape[1] or y1 > e_g.shape[0]:
            raise ValueError(f"edge ROI {k} leaves the crop; raise crop_margin_px")
        if rnorm < 1e-3 * xres:
            kind = "v" if vertical else "h"
        else:
            kind = "tangential" if abs(float(nvec @ rvec) / rnorm) > math.sqrt(0.5) else "sagittal"
        rois.append({"edge": k, "kind": kind, "vertical": bool(vertical), "roi": [x0, y0, x1, y1],
                     "normal_deg": (sq["theta_deg"] + 90 * k) % 360})  # fmt: skip
    return rois


def _sfr_metrics(roi: np.ndarray, vertical: bool, pitch_um: float) -> dict:
    import sfr_analysis as sfr

    a = roi if vertical else roi.T
    r = sfr.slanted_edge_sfr(a, flatfield=True)
    lpmm = sfr.cycles_per_mm(r.frequency_cy_per_px, pitch_um)
    out = {
        "mtf50_lpmm": float(sfr.cycles_per_mm(r.mtf50_cy_per_px, pitch_um)),
        "mtf10_lpmm": float(sfr.cycles_per_mm(r.mtf10_cy_per_px, pitch_um)),
        "edge_angle_deg": float(r.angle_deg),
    }
    for f in (41.67, 83.33, 166.67):
        out[f"mtf_{int(round(f))}lpmm"] = float(np.interp(f, lpmm, r.mtf, right=np.nan))
    out["_curve"] = (lpmm, r.mtf)
    return out


def _channel_images(e_rgb: np.ndarray, roi: list[int], sampling: str):
    """Yield (channel, image, pitch_factor) for 'full' (pre-CFA, 3 planes) or 'cfa' (4 RGGB planes)."""
    x0, y0, x1, y1 = roi
    if sampling == "full":
        for i, c in enumerate(CHANNEL_NAMES):
            yield c, e_rgb[y0:y1, x0:x1, i], 1
    else:
        for c, (dy, dx, i) in RGGB_PLANES.items():
            yield c, e_rgb[y0 + dy : y1 : 2, x0 + dx : x1 : 2, i], 2


def add_noise(e: np.ndarray, rng: np.random.Generator, emva: dict, adc: dict) -> np.ndarray:
    """Shot + read noise, gain quantisation, full-well and ADC clipping; returns electrons."""
    fw = float(adc["full_well_e"])
    k = float(emva["overall_system_gain_K_e_per_DN"])
    sig = rng.poisson(np.clip(e, 0, None)).astype(np.float64)
    sig = np.minimum(sig, fw) + rng.normal(0.0, float(emva["sigma_d_e"]), e.shape)
    dn = np.clip(np.round(sig / k), 0, 2 ** int(adc["bit_depth"]) - 1)
    return dn * k


def cmd_score(args) -> None:
    study = args.study_dir
    cfg = _load_cfg(study, "steps", "patches")
    models = {k: _recipe(v) for k, v in cfg["recipes"].items()}
    pitch = float(models["B"]["sensor"]["pixel_pitch_um"])
    ref_step = min(cfg["steps"], key=lambda s: abs(s["dz_um"]))
    s0 = cfg["seeds"][0]

    def load(arm, tag, pid, seed):
        f = study / "electrons" / arm / tag / f"{pid}_s{seed}.npz"
        return np.load(f)["e_rgb"].astype(np.float64) if f.exists() else None

    rois, scale = {}, None
    for p in cfg["patches"]:
        ref = load("B", ref_step["tag"], p["id"], s0)
        if ref is None:
            raise SystemExit(f"reference electrons missing for {p['id']} ({ref_step['tag']})")
        rois[p["id"]] = edge_rois(ref[..., 1], p["box"], cfg)
        if scale is None:  # centre patch (lowest field): exposure from its bright interior
            g = ref[..., 1]
            scale = cfg["noise"]["target_fullwell_fraction"] * float(models["B"]["noise"]["adc"]["full_well_e"]) / float(
                np.percentile(g, 99.0))  # fmt: skip
    _save(study / "scores" / "rois.json", {"reference_step": ref_step["tag"], "exposure_scale": scale, "rois": rois})

    rows, curves = [], {}
    nz = cfg["noise"]
    for arm, model in models.items():
        emva, adc = model["noise"]["emva"], model["noise"]["adc"]
        for st in cfg["steps"]:
            for p in cfg["patches"]:
                for seed in cfg["seeds"]:
                    e = load(arm, st["tag"], p["id"], seed)
                    if e is None:
                        continue
                    e = e * scale
                    trials = [("clean", None, e)]
                    rng = np.random.default_rng([nz["seed"], seed, int(round(st["dz_um"] * 10)) + 10000])
                    for t in range(int(nz["trials"])):
                        trials.append(("noisy", t, add_noise(e, rng, emva, adc)))
                    for pass_name, trial, img in trials:
                        for r in rois[p["id"]]:
                            for sampling in ("full", "cfa") if pass_name == "clean" else ("cfa",):
                                for ch, plane, fac in _channel_images(img, r["roi"], sampling):
                                    try:
                                        m = _sfr_metrics(plane, r["vertical"], pitch * fac)
                                    except Exception as exc:  # one bad ROI must not lose the sweep
                                        print(f"sfr failed {arm} {st['tag']} {p['id']} e{r['edge']} {ch}: {exc}",
                                              file=sys.stderr)  # fmt: skip
                                        continue
                                    curve = m.pop("_curve")
                                    if pass_name == "clean" and seed == s0:
                                        curves[f"{arm}|{st['tag']}|{p['id']}|{r['edge']}|{sampling}|{ch}"] = [
                                            curve[0][curve[0] <= 250].tolist(),
                                            curve[1][curve[0] <= 250].tolist(),
                                        ]
                                    rows.append({"arm": arm, "dz_um": st["dz_um"], "patch": p["id"],
                                                 "field": round(p["field_measured"], 4), "edge": r["edge"],
                                                 "kind": r["kind"], "sampling": sampling, "channel": ch,
                                                 "pass": pass_name, "trial": "" if trial is None else trial,
                                                 "seed": seed, **m})  # fmt: skip
        print(f"scored arm {arm}", flush=True)
    out = study / "scores" / "sfr.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    _save(study / "scores" / "mtf_curves.json", curves)
    print(f"{len(rows)} rows -> {out}")


# ============================================================================ report
def best_focus(dz: np.ndarray, y: np.ndarray) -> dict:
    """Peak of a through-focus curve: quadratic fit to the 5 points around the maximum."""
    ok = np.isfinite(y)
    dz, y = dz[ok], y[ok]
    if y.size < 5:
        return {"best_dz_um": math.nan, "peak": math.nan, "dof50_um": math.nan, "edge_of_sweep": True}
    i = int(np.argmax(y))
    lo, hi = max(0, i - 2), min(y.size, i + 3)
    edge = i in (0, y.size - 1)
    a, b, c = np.polyfit(dz[lo:hi], y[lo:hi], 2) if hi - lo >= 3 and not edge else (0.0, 0.0, y[i])
    if a < 0:
        x = -b / (2 * a)
        peak = c - b * b / (4 * a)
        if not (dz[lo] <= x <= dz[hi - 1]):
            x, peak = dz[i], y[i]
    else:
        x, peak = dz[i], y[i]
    return {"best_dz_um": float(x), "peak": float(peak), "dof50_um": width_above(dz, y, 0.5 * peak, x),
            "edge_of_sweep": bool(edge)}  # fmt: skip


def width_above(dz: np.ndarray, y: np.ndarray, level: float, centre: float) -> float:
    """Width of the contiguous interval around ``centre`` where y >= level (linear interpolation)."""
    if not np.isfinite(level) or np.nanmax(y) < level:
        return math.nan
    i = int(np.argmin(np.abs(dz - centre)))
    if y[i] < level:
        i = int(np.argmax(y))
    lo, hi = i, i
    while lo > 0 and y[lo - 1] >= level:
        lo -= 1
    while hi < y.size - 1 and y[hi + 1] >= level:
        hi += 1
    if lo == 0 or hi == y.size - 1:
        return math.nan  # not bracketed by the sweep
    xl = np.interp(level, [y[lo - 1], y[lo]], [dz[lo - 1], dz[lo]])
    xr = np.interp(level, [y[hi + 1], y[hi]], [dz[hi + 1], dz[hi]])
    return float(xr - xl)


def converge_dz(dz: np.ndarray, a: np.ndarray, b: np.ndarray, tol: float, centre: float) -> tuple[float, float]:
    """Smallest defocus beyond which |A-B| < tol * peak(B) on each side of ``centre`` (nan if never).

    Normalised by B's peak, not pointwise by B: far from focus both curves go to ~0 and a pointwise
    ratio is noise."""
    rel = np.abs(a - b) / max(float(np.nanmax(np.abs(b))), 1e-9)
    out = []
    for side in (-1, 1):
        sel = (dz - centre) * side >= 0
        d, r = np.abs(dz[sel] - centre), rel[sel]
        order = np.argsort(d)
        d, r = d[order], r[order]
        bad = np.nonzero(r >= tol)[0]
        if bad.size == 0:
            out.append(0.0)
        elif bad[-1] == d.size - 1:
            out.append(math.nan)
        else:
            out.append(float(d[bad[-1] + 1]))
    return out[0], out[1]


def cmd_report(args) -> None:
    study = args.study_dir
    cfg = _load_cfg(study, "steps", "patches")
    metric = args.metric or cfg["metric"]
    with (study / "scores" / "sfr.csv").open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["dz_um"] = float(r["dz_um"])
        r["v"] = float(r[metric]) if r[metric] not in ("", "nan") else math.nan

    # mean over seeds (clean) or seeds x trials (noisy) per curve point; pair edges of the same kind
    from collections import defaultdict

    acc = defaultdict(list)
    for r in rows:
        key = (r["arm"], r["pass"], r["sampling"], r["patch"], r["field"], r["kind"], r["channel"], r["dz_um"])
        acc[key].append(r["v"])
    curves = defaultdict(dict)
    spread = defaultdict(dict)
    for (arm, ps, smp, patch, field, kind, ch, dz), v in acc.items():
        v = np.asarray(v, float)
        curves[(arm, ps, smp, patch, field, kind, ch)][dz] = float(np.nanmean(v))
        spread[(arm, ps, smp, patch, field, kind, ch)][dz] = float(np.nanstd(v))

    summary = []
    for key, pts in sorted(curves.items()):
        arm, ps, smp, patch, field, kind, ch = key
        dz = np.array(sorted(pts))
        y = np.array([pts[d] for d in dz])
        bf = best_focus(dz, y)
        bf["dof_fixed_um"] = width_above(dz, y, cfg["dof_fixed_threshold"], bf["best_dz_um"])
        bf["sd_at_peak"] = spread[key][float(dz[int(np.nanargmax(y))])] if np.isfinite(y).any() else math.nan
        summary.append({"arm": arm, "pass": ps, "sampling": smp, "patch": patch, "field": field, "kind": kind,
                        "channel": ch, "metric": metric, **bf})  # fmt: skip

    # A vs B, per curve
    idx = {(s["pass"], s["sampling"], s["patch"], s["kind"], s["channel"], s["arm"]): s for s in summary}
    ab = []
    for key, pts_a in curves.items():
        arm, ps, smp, patch, field, kind, ch = key
        if arm != "A" or (("B",) + key[1:]) not in curves:
            continue
        pts_b = curves[("B",) + key[1:]]
        dz = np.array(sorted(set(pts_a) & set(pts_b)))
        a = np.array([pts_a[d] for d in dz])
        b = np.array([pts_b[d] for d in dz])
        sa, sb = idx[(ps, smp, patch, kind, ch, "A")], idx[(ps, smp, patch, kind, ch, "B")]
        cl, cr = converge_dz(dz, a, b, cfg["converge_rel_tol"], sb["best_dz_um"])
        ab.append({"pass": ps, "sampling": smp, "patch": patch, "field": field, "kind": kind, "channel": ch,
                   "metric": metric, "peak_A": sa["peak"], "peak_B": sb["peak"],
                   "peak_ratio_A_over_B": sa["peak"] / sb["peak"] if sb["peak"] else math.nan,
                   "best_dz_A_um": sa["best_dz_um"], "best_dz_B_um": sb["best_dz_um"],
                   "best_dz_shift_um": sa["best_dz_um"] - sb["best_dz_um"],
                   "dof50_A_um": sa["dof50_um"], "dof50_B_um": sb["dof50_um"],
                   "converge_neg_um": cl, "converge_pos_um": cr,
                   "max_abs_diff": float(np.nanmax(np.abs(a - b)))})  # fmt: skip

    rep = study / "report"
    rep.mkdir(parents=True, exist_ok=True)
    for name, data in (("through_focus_summary.csv", summary), ("ab_comparison.csv", ab)):
        if data:
            with (rep / name).open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
                w.writeheader()
                w.writerows(data)
    _figures(curves, spread, rep, metric, cfg)
    _summary_md(ab, summary, rep, metric, cfg)
    print(f"report -> {rep}")


COLORS = {"R": "#ec4647", "G": "#008a17", "Gr": "#008a17", "Gb": "#008a17", "B": "#257de0"}
MARKERS = {"R": "o", "G": "s", "Gr": "s", "Gb": "D", "B": "^"}


def _figures(curves, spread, rep: Path, metric: str, cfg: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for smp in ("full", "cfa"):
        keys = [k for k in curves if k[1] == "clean" and k[2] == smp]
        patches = sorted({(k[4], k[3]) for k in keys}, key=lambda t: float(t[0]))
        kinds_by_patch = {p: sorted({k[5] for k in keys if k[3] == p}) for _f, p in patches}
        ncol = max(len(v) for v in kinds_by_patch.values()) if kinds_by_patch else 1
        if not patches:
            continue
        fig, axes = plt.subplots(len(patches), ncol, figsize=(4.6 * ncol, 3.3 * len(patches)), squeeze=False,
                                 sharex=True, sharey=True)  # fmt: skip
        for i, (field, patch) in enumerate(patches):
            for j, kind in enumerate(kinds_by_patch[patch]):
                ax = axes[i, j]
                for ch in ("R", "G", "B") if smp == "full" else ("R", "Gr", "Gb", "B"):
                    for arm, ls in (("A", "-"), ("B", "--")):
                        k = (arm, "clean", smp, patch, field, kind, ch)
                        if k not in curves:
                            continue
                        dz = np.array(sorted(curves[k]))
                        y = np.array([curves[k][d] for d in dz])
                        sd = np.array([spread[k][d] for d in dz])
                        ax.plot(dz, y, ls, color=COLORS[ch], lw=2, marker=MARKERS[ch], ms=4, markevery=2,
                                label=f"{ch} · arm {arm}")  # fmt: skip
                        ax.fill_between(dz, y - sd, y + sd, color=COLORS[ch], alpha=0.12, lw=0)
                ax.set_title(f"field {float(field):.2f} · {kind}", fontsize=10, color="#191919")
                ax.grid(True, color="#e6e6e6", lw=0.8)
                for s in ("top", "right"):
                    ax.spines[s].set_visible(False)
                if i == len(patches) - 1:
                    ax.set_xlabel("sensor offset dz (µm, + = away from lens)")
                if j == 0:
                    ax.set_ylabel(metric.replace("_", " "))
            for j in range(len(kinds_by_patch[patch]), ncol):
                axes[i, j].axis("off")
        h, lab = axes[0, 0].get_legend_handles_labels()
        fig.legend(
            h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=min(8, len(lab)), frameon=False, fontsize=8
        )
        fig.suptitle(f"Through-focus {metric} — A solid (geom + diffraction), B dashed (geom only); "
                     f"{'pre-CFA 3 µm' if smp == 'full' else 'RGGB planes 6 µm'}; band = ±1 sd over seeds",
                     y=0.995, fontsize=10)  # fmt: skip
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(rep / f"through_focus_{smp}.png", dpi=150)
        plt.close(fig)


def _summary_md(ab, summary, rep: Path, metric: str, cfg: dict) -> None:
    lines = [f"# Through-focus fidelity: {cfg['recipes']['A']} (A) vs {cfg['recipes']['B']} (B)", "",
             f"Metric: `{metric}`. dz grid {cfg['dz_um']}, seeds {cfg['seeds']}, {cfg['spp']} spp, "
             f"film pitch {cfg['optics']['film_pitch_um']:.4f} um, traced f/{cfg['optics']['traced_f_number']:.2f}.",
             "", "## A vs B (clean pass, pre-CFA)", "",
             "| field | edge | ch | peak A | peak B | A/B | best dz A | best dz B | DOF50 A | DOF50 B | "
             "converged by (−/+) |", "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in sorted(ab, key=lambda r: (float(r["field"]), r["kind"], r["channel"])):
        if r["pass"] != "clean" or r["sampling"] != "full":
            continue
        lines.append(f"| {float(r['field']):.2f} | {r['kind']} | {r['channel']} | {r['peak_A']:.3f} | "
                     f"{r['peak_B']:.3f} | {r['peak_ratio_A_over_B']:.3f} | {r['best_dz_A_um']:+.1f} | "
                     f"{r['best_dz_B_um']:+.1f} | {r['dof50_A_um']:.1f} | {r['dof50_B_um']:.1f} | "
                     f"{r['converge_neg_um']:.0f} / {r['converge_pos_um']:.0f} µm |")  # fmt: skip
    lines += ["", "DOF50: full width (µm) of the dz interval where the metric stays above half its peak "
              "(nan: not bracketed by the sweep). 'Converged by': smallest |dz − best dz(B)| beyond which "
              f"|A − B| < {cfg['converge_rel_tol']:.0%} of B's peak on that side (nan: not within the sweep).", "",
              "Figures: `through_focus_full.png` (pre-CFA), `through_focus_cfa.png` (RGGB planes). "
              "Full tables: `through_focus_summary.csv`, `ab_comparison.csv`."]  # fmt: skip
    (rep / "summary.md").write_text("\n".join(lines) + "\n")


# ============================================================================ CLI
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn):
        p = sub.add_parser(name)
        p.add_argument("--study-dir", type=Path, required=True)
        p.add_argument("--dry-run", action="store_true")
        p.add_argument("--force", action="store_true", help="redo outputs that already exist")
        p.set_defaults(fn=fn)
        return p

    p = add("plan", cmd_plan)
    p.add_argument("--recipe-a")
    p.add_argument("--recipe-b")
    p = add("locate", cmd_locate)
    p.add_argument("--exr", type=Path, default=None, help="use an existing low-res full-frame render")
    p.add_argument("--n-patches", type=int, default=3)
    p = add("render", cmd_render)
    p.add_argument("--only-dz", type=float, nargs="+", default=None)
    add("process", cmd_process)
    add("score", cmd_score)
    p = add("report", cmd_report)
    p.add_argument("--metric", default=None, help="sfr.csv column, e.g. mtf50_lpmm, mtf_83lpmm, mtf_167lpmm")

    def run_all(a):
        for fn in (cmd_plan, cmd_locate, cmd_render, cmd_process, cmd_score, cmd_report):
            a.recipe_a = getattr(a, "recipe_a", None)
            a.recipe_b = getattr(a, "recipe_b", None)
            a.exr, a.n_patches, a.only_dz, a.metric = None, 3, None, None
            fn(a)
            if a.dry_run and fn in (cmd_locate,):
                print("dry run stops after locate: later stages need its output", file=sys.stderr)
                return

    add("all", run_all)
    args = ap.parse_args()
    args.study_dir = args.study_dir.resolve()
    args.fn(args)


if __name__ == "__main__":
    main()
