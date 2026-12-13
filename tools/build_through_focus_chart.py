#!/usr/bin/env python3
"""Flat slanted-edge chart for through-focus studies (ISO 12233-style, edges only).

One plane, square to the camera at ``--cam-dist``, carrying a bright slanted square on a
darker surround at each field point. Each square is aligned to the local radial /
tangential frame of its field point and then rotated by ``--slant-deg``, so its four
edges give two tangential (meridional) and two sagittal SFR measurements:

* edge normal ~ radial      -> tangential (meridional) MTF
* edge normal ~ tangential  -> sagittal MTF

The centre patch has no radial direction; its edges are labelled ``h`` / ``v``.

Field points are given as fractions of the image half-diagonal (``--fields``) at one
azimuth (``--azimuth-deg``, default 0: the horizontal axis). The default keeps every edge
within ~5 deg of the pixel rows/columns, which ISO 12233 slanted-edge SFR needs; at any other
azimuth the radial/tangential edges sit at that angle to the pixel grid and cannot be scored
without resampling. On the horizontal axis of a 3:2 film, field 0.8 (of the half-diagonal) lies
at 0.96 of the half-width, so its outer edge is ~75 px from the frame edge at 3.0 um. Object positions use the
paraxial magnification of the lens (``h_obj = h_img (s - f) / f``), so lens distortion
moves the patches slightly off their nominal field; the analysis should use the field
measured from the render (``tools/through_focus.py locate``), not the nominal one.

Contrast defaults to 4:1 (ISO 12233:2017 recommendation for the e-SFR edge), spectrally
flat greys, so the edge is neither clipped nor dominated by noise at any focus step.

The film geometry is pbrt's realistic-camera default (35 mm diagonal). For the 3.0 um
study pixel use ``--xres 9708 --yres 6472`` and render only crop windows around the
patches (``pbrt --cropwindow``); a full frame at that size is not intended.

    venv/bin/python tools/build_through_focus_chart.py \\
        --lensfile config/lenses/wide_22mm.dat --aperture-diameter-mm 8.708 \\
        --focus-distance 4.0 --lens-dispersion-split --xres 9708 --yres 6472

Writes ``through_focus_chart.pbrt`` and ``through_focus_chart.json`` (patch and edge
geometry) to ``--out-dir`` (default ``scenes/generated/through_focus``).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import build_image_quality_targets as iqt
import lens_prescription as lp

FILM_DIAGONAL_MM = 35.0  # pbrt-v4 RealisticCamera default


def _quad(points: list[tuple[float, float]], z: float, refl: float) -> list[str]:
    """Bilinear patch, points in order (ll, lr, ul, ur)."""
    p = "   ".join(f"{x:.6g} {y:.6g} {z:.6g}" for x, y in points)
    return [
        "AttributeBegin",
        f'    Material "diffuse" "rgb reflectance" [{refl:.6g} {refl:.6g} {refl:.6g}]',
        '    Shape "bilinearmesh"',
        f'        "point3 P" [ {p} ]',
        '        "point2 uv" [ 0 0   1 0   0 1   1 1 ]',
        "AttributeEnd",
        "",
    ]


def _rot(x: float, y: float, a: float) -> tuple[float, float]:
    c, s = math.cos(a), math.sin(a)
    return c * x - s * y, s * x + c * y


def film_size_mm(xres: int, yres: int) -> tuple[float, float]:
    d = math.hypot(xres, yres)
    return FILM_DIAGONAL_MM * xres / d, FILM_DIAGONAL_MM * yres / d


def object_scale(efl_mm: float, cam_dist_m: float) -> float:
    """Object height per image height (paraxial): (s - f) / f."""
    s_mm = cam_dist_m * 1000.0
    return (s_mm - efl_mm) / efl_mm


def build_patches(args: argparse.Namespace, efl_mm: float) -> list[dict]:
    fw, fh = film_size_mm(args.xres, args.yres)
    half_diag = 0.5 * math.hypot(fw, fh)
    az_deg = args.azimuth_deg if args.azimuth_deg is not None else math.degrees(math.atan2(fh, fw))
    k = object_scale(efl_mm, args.cam_dist)
    pitch_mm = FILM_DIAGONAL_MM / math.hypot(args.xres, args.yres)
    side_m = args.square_px * pitch_mm * k / 1000.0
    slant = math.radians(args.slant_deg)

    patches = []
    for i, frac in enumerate(args.fields):
        r_img = frac * half_diag
        az = math.radians(az_deg)
        cx, cy = (r_img * k / 1000.0 * math.cos(az), r_img * k / 1000.0 * math.sin(az))
        # Square frame: local x along the radial direction (or world x at the centre).
        frame = az if frac > 0 else 0.0
        a = frame + slant
        edges = []
        for name, (nx, ny) in {"+r": (1, 0), "-r": (-1, 0), "+t": (0, 1), "-t": (0, -1)}.items():
            nxw, nyw = _rot(nx, ny, a)
            if frac > 0:
                kind = "tangential" if name.endswith("r") else "sagittal"
            else:
                kind = "v" if name.endswith("r") else "h"  # normal along x: vertical edge
            edges.append(
                {
                    "edge": name,
                    "kind": kind,
                    "normal_world_xy": [round(nxw, 6), round(nyw, 6)],
                    "midpoint_world_xy": [round(cx + nxw * side_m / 2, 6), round(cy + nyw * side_m / 2, 6)],
                }
            )
        h = side_m / 2
        corners = [_rot(x, y, a) for x, y in ((-h, -h), (h, -h), (-h, h), (h, h))]
        patches.append(
            {
                "id": f"f{int(round(frac * 100)):03d}",
                "index": i,
                "field_fraction_nominal": frac,
                "image_radius_mm_nominal": round(r_img, 4),
                "azimuth_deg": round(az_deg, 4) if frac > 0 else None,
                "centre_world_xy": [round(cx, 6), round(cy, 6)],
                "side_m": round(side_m, 6),
                "side_px_nominal": args.square_px,
                "rotation_deg": round(math.degrees(a), 4),
                "corners_world_xy": [[round(cx + x, 6), round(cy + y, 6)] for x, y in corners],
                "edges": edges,
            }
        )
    return patches


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    repo_default = Path(__file__).resolve().parent.parent
    ap.add_argument("--repo-root", type=Path, default=repo_default)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--name", default="through_focus_chart")
    ap.add_argument(
        "--fields", type=float, nargs="+", default=[0.0, 0.5, 0.8], help="fractions of the image half-diagonal"
    )
    ap.add_argument("--azimuth-deg", type=float, default=0.0, help="field azimuth, deg (0 = horizontal axis)")
    ap.add_argument(
        "--square-px",
        type=float,
        default=200,
        help="bright square side in pixels of this film (nominal); scale it with the pixel pitch to keep the chart identical at another resolution",
    )
    ap.add_argument("--slant-deg", type=float, default=5.0)
    ap.add_argument("--bright", type=float, default=0.60)
    ap.add_argument("--dark", type=float, default=0.15)
    ap.add_argument("--chart-margin", type=float, default=1.3, help="chart size / object field size")

    ap.add_argument("--light-scale", type=float, default=1.0)
    ap.add_argument("--cam-dist", type=float, default=4.0)
    ap.add_argument("--camera", choices=("perspective", "pinhole", "thinlens", "realistic"), default="realistic")
    ap.add_argument("--fov", type=float, default=32.0, help="pinhole/thinlens only")
    ap.add_argument("--lens-dispersion", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--lens-dispersion-split", action="store_true")
    ap.add_argument("--lensfile", type=str, default="config/lenses/wide_22mm.dat")
    ap.add_argument("--aperture-diameter-mm", type=float, default=8.708)
    ap.add_argument("--focus-distance", type=float, default=None, help="pbrt focusdistance (default: --cam-dist)")
    ap.add_argument("--thinlens-lens-radius", type=float, default=0.0)
    ap.add_argument("--thinlens-focal-distance", type=float, default=None)

    ap.add_argument("--film", choices=("rgb", "spectral"), default="spectral")
    ap.add_argument("--xres", type=int, default=9708)
    ap.add_argument("--yres", type=int, default=6472)
    ap.add_argument("--pixelsamples", type=int, default=1024)
    ap.add_argument("--spectral-nbuckets", type=int, default=64)
    ap.add_argument("--spectral-lambda-min", type=float, default=360.0)
    ap.add_argument("--spectral-lambda-max", type=float, default=830.0)
    ap.add_argument("--film-output", default=None, help="EXR path written by pbrt (default out/<name>.exr)")
    args = ap.parse_args()

    repo = args.repo_root.resolve()
    out_dir = (args.out_dir or repo / "scenes" / "generated" / "through_focus").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (repo / "out").mkdir(parents=True, exist_ok=True)

    lens_path = iqt.resolve_lensfile(repo, args.lensfile)
    efl_mm, _ = lp.paraxial_focal_lengths_mm(lp.load_lens_file(lens_path))
    patches = build_patches(args, efl_mm)

    fw, fh = film_size_mm(args.xres, args.yres)
    k = object_scale(efl_mm, args.cam_dist)
    chart_w = fw * k / 1000.0 * args.chart_margin
    chart_h = fh * k / 1000.0 * args.chart_margin

    film_output = args.film_output or f"out/{args.name}.exr"
    lines = iqt._scene_header(args, out_dir, repo, film_output, args.name)
    lines[0] = f"# Generated by tools/build_through_focus_chart.py ({args.name})"
    hw, hh = chart_w / 2, chart_h / 2
    lines += ["# Chart surround"]
    lines += _quad([(-hw, -hh), (hw, -hh), (-hw, hh), (hw, hh)], 0.0, args.dark)
    for p in patches:
        lines += [f"# Patch {p['id']}: field {p['field_fraction_nominal']:g}, rotation {p['rotation_deg']:g} deg"]
        lines += _quad([tuple(c) for c in p["corners_world_xy"]], 0.001, args.bright)
    scene_path = out_dir / f"{args.name}.pbrt"
    scene_path.write_text("\n".join(lines) + "\n")

    focus = float(args.focus_distance) if args.focus_distance is not None else float(args.cam_dist)
    manifest = {
        "generator": "tools/build_through_focus_chart.py",
        "scene": iqt._rel(repo, scene_path),
        "film": {
            "type": args.film,
            "xresolution": args.xres,
            "yresolution": args.yres,
            "diagonal_mm": FILM_DIAGONAL_MM,
            "pixel_pitch_um": round(1000 * FILM_DIAGONAL_MM / math.hypot(args.xres, args.yres), 5),
            "output": film_output,
        },
        "camera": {
            "type": args.camera,
            "cam_dist": args.cam_dist,
            "lensfile": iqt._rel(repo, lens_path),
            "efl_mm_paraxial": round(efl_mm, 4),
            "aperture_diameter_mm": args.aperture_diameter_mm,
            "focus_distance": focus,
            "dispersion": bool(args.lens_dispersion),
            "dispersion_split": bool(args.lens_dispersion_split),
        },
        "chart": {
            "plane_z_m": 0.0,
            "size_m": [round(chart_w, 4), round(chart_h, 4)],
            "bright_reflectance": args.bright,
            "dark_reflectance": args.dark,
            "slant_deg": args.slant_deg,
            "object_per_image_scale": round(k, 4),
        },
        "patches": patches,
    }
    man_path = out_dir / f"{args.name}.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {scene_path}\nWrote {man_path}")


if __name__ == "__main__":
    main()
