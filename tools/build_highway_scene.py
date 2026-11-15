#!/usr/bin/env python3
"""Build a spectral pbrt-v4 highway scene (road, markings, cars, barriers, signs, vegetation, sun + sky).

A three-lane-per-direction divided highway (US-style markings: yellow left edge, dashed
white lane lines, solid white right edge) with a concrete median barrier, W-beam guard rails,
guide/speed signs, rolling grass terrain with trees and shrubs, and traffic. The camera
sits at windscreen/ADAS height looking down the road. World units are metres, y up, the
road runs along +z and +x is image-right.

Lighting is absolute: a spectral ``distant`` sun (air-mass dependent solar SPD) plus an
equal-area sky (Poly Haven HDRI with the sun removed, or an analytic CIE clear sky), both
set with pbrt's photometric ``illuminance``. The manifest records the resulting horizontal
illuminance at the road (``lighting.reference_illuminance_lux``) and its EXR-unit value, so
tools/pbrt_spectral_exr_to_electrons.py converts to electrons in absolute units.

Third-party assets come from tools/fetch_highway_assets.py. ``--allow-missing-assets``
falls back to proxy cars, analytic sky and untextured surfaces (used by the tests).

    venv/bin/python tools/fetch_highway_assets.py
    venv/bin/python tools/build_highway_scene.py --camera realistic
    third_party/pbrt-v4/build/pbrt scenes/generated/highway/highway.pbrt
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from lens_glass import pbrt_camera_lines

sys.path.insert(0, str(Path(__file__).resolve().parent))

import coat_calibration as coat_cal  # noqa: E402
import highway_atmosphere as atmosphere  # noqa: E402
import highway_backdrop as backdrop  # noqa: E402
import highway_incar  # noqa: E402
import highway_materials as hmat  # noqa: E402
import highway_night as night  # noqa: E402
import highway_rain as rain  # noqa: E402
import highway_signs as sign_scene  # noqa: E402
import highway_snow as snow  # noqa: E402
import highway_swir as swir  # noqa: E402
import highway_variety as variety  # noqa: E402
import highway_vru as vru  # noqa: E402
import highway_wet as wet  # noqa: E402
import light_layers  # noqa: E402
import plant_variants  # noqa: E402
import road_rtable as rt  # noqa: E402
from fetch_highway_assets import cache_root, load_asset_manifest  # noqa: E402
from highway_road_wear import (  # noqa: E402
    TILE_M,
    TONE_TILE_M,
    WEAR_LEVELS,
    RoadWear,
    detiled_maps,
    linear_normal_map,
    tonal_mask,
)
from highway_sky import (  # noqa: E402
    analytic_clear_sky,
    clear_sky_illuminance_lux,
    read_rgb_exr,
    solar_direct_spectrum,
    write_rgb_exr,
)
from highway_spectra import CAR_PAINTS, SURFACES, reflectance  # noqa: E402
from highway_spectral_sky import spectral_sky_light  # noqa: E402
from pbrt_spectral_exr_to_electrons import PBRT_CIE_Y_INTEGRAL  # noqa: E402

DEFAULT_REALISTIC_LENSFILE = "config/lenses/wide_22mm.dat"
SKIES = {
    "kloofendal_43d_clear": "sky_kloofendal_43d_clear",
    "kloofendal_48d_partly_cloudy": "sky_kloofendal_48d_partly_cloudy",
    "syferfontein_6d_clear": "sky_syferfontein_6d_clear",
    "analytic": None,
    "hosek": None,
    "prague": None,
}
CAR_MODELS = ("car_bmw_m6", "car_pontiac_gto", "car_vintage")
LANE_W = 3.66  # 12 ft
N_LANES = 3
LEFT_SHOULDER, RIGHT_SHOULDER = 1.2, 3.0
MEDIAN_W = 2.0
DASH, GAP = 3.05, 9.14  # MUTCD broken line: 10 ft dash, 30 ft gap
ROAD_Z0, ROAD_Z1 = -40.0, 1500.0

# (lane index 0 = leftmost/fast, distance ahead [m], model, paint, yaw jitter [deg]); oncoming: lane < 0.
DEFAULT_TRAFFIC = [
    (1, 16.0, "car_bmw_m6", "red", 0.0),
    (2, 27.0, "car_pontiac_gto", "silver", 0.4),
    (0, 41.0, "car_bmw_m6", "white", -0.3),
    (1, 64.0, "car_vintage", "blue", 0.0),
    (2, 90.0, "car_bmw_m6", "black", 0.2),
    (0, 125.0, "car_pontiac_gto", "darkgreen", 0.0),
    (-1, 58.0, "car_bmw_m6", "gray", 0.0),
    (-2, 110.0, "car_bmw_m6", "silver", 0.0),
]


def _rel(repo: Path, p: Path) -> str:
    try:
        return str(p.resolve().relative_to(repo))
    except ValueError:
        return str(p.resolve())


def _f(x: float) -> str:
    return f"{x:.6g}"


def _pts(a: np.ndarray) -> str:
    return " ".join(_f(v) for v in np.asarray(a, dtype=np.float64).ravel())


def _idx(a: np.ndarray) -> str:
    return " ".join(map(str, np.asarray(a, dtype=np.int64).ravel()))


def mesh(p: np.ndarray, tri: np.ndarray, uv: np.ndarray | None = None, n: np.ndarray | None = None) -> list[str]:
    p, tri, uv, n = variety.warp_mesh(p, tri, uv, n)
    out = ['Shape "trianglemesh"', f'    "point3 P" [ {_pts(p)} ]', f'    "integer indices" [ {_idx(tri)} ]']
    if uv is not None:
        out.append(f'    "point2 uv" [ {_pts(uv)} ]')
    if n is not None:
        out.append(f'    "normal N" [ {_pts(n)} ]')
    return out


def quads_mesh(rects: list[tuple[float, float, float, float]], y: float) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal rectangles (x0, x1, z0, z1) at height y, facing up."""
    p, t = [], []
    for i, (x0, x1, z0, z1) in enumerate(rects):
        p += [(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)]
        b = 4 * i
        t += [(b, b + 2, b + 1), (b, b + 3, b + 2)]
    return np.array(p), np.array(t)


def extrude_profile(profile: list[tuple[float, float]], x0: float, z0: float, z1: float, flip: bool = False):
    """Extrude a (lateral offset, height) polyline along z at lateral position x0."""
    sgn = -1.0 if flip else 1.0
    p, t = [], []
    n = len(profile)
    for z in (z0, z1):
        for dx, h in profile:
            p.append((x0 + sgn * dx, h, z))
    for i in range(n - 1):
        a, b, c, d = i, i + 1, n + i, n + i + 1
        t += [(a, c, b), (b, c, d)]
    return np.array(p), np.array(t)


def box(cx: float, y0: float, cz: float, sx: float, sy: float, sz: float):
    x0, x1, y1, z0, z1 = cx - sx / 2, cx + sx / 2, y0 + sy, cz - sz / 2, cz + sz / 2
    p = np.array(
        [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    )
    t = np.array(
        [
            (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
            (3, 7, 6), (3, 6, 2), (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5),
        ]
    )  # fmt: skip
    return p, t


def write_spd(path: Path, wl: np.ndarray, val: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(f"{w:.1f} {v:.6g}" for w, v in zip(wl, val)) + "\n")


# --road / --verge texture -> spectral shape (spd/<name>.spd) that its mean-1 luminance map scales.
STRUCTURED_ROADS = {"pavingstones070", "pavingstones128"}  # regular joint pattern: no stochastic re-tiling
ROAD_SURFACES = {
    "asphalt031": "asphalt_aged",
    "asphalt026c": "asphalt_aged",
    "asphalt023s": "asphalt_new",
    "asphalt030": "asphalt_aged",
    "asphalt021": "asphalt_aged",
    "concrete046": "concrete",
    "pavingstones070": "concrete",
    "pavingstones128": "concrete",
}
VERGE_SURFACES = {"grass004": "grass", "gravel023": "concrete", "ground062s": "soil"}


LEAF_BACKGROUND_Y = 0.01  # linear luminance below which a leaf-atlas texel is the black background


def luminance_texture(src: Path, dst: Path, size: int = 1024, foreground_y: float | None = None) -> None:
    """Linear luminance of an sRGB colour map, normalised to mean 1 (float EXR, single channel).

    With ``foreground_y`` the mean is taken over texels with luminance >= ``foreground_y`` only, so a
    leaf atlas whose cards are mostly black background is normalised over the leaves themselves
    (``foreground_y=LEAF_BACKGROUND_Y``). Normalising over the whole atlas scaled the leaves of
    ``veg_island_tree_02`` (75 % background) by 1/0.03 instead of 1/0.12."""
    import derived_cache
    import OpenEXR
    from PIL import Image

    def make(ps: list[Path]) -> None:
        _luminance_exr(src, ps[0], size, foreground_y, OpenEXR, Image)

    k = derived_cache.key("lum", [luminance_texture, _luminance_exr], [src], size=size, foreground_y=foreground_y)
    derived_cache.materialize(k, [dst], make)


def _luminance_exr(src: Path, dst: Path, size: int, foreground_y: float | None, OpenEXR, Image) -> None:
    im = np.asarray(Image.open(src).convert("RGB").resize((size, size), Image.LANCZOS), dtype=np.float64) / 255.0
    lin = np.where(im <= 0.04045, im / 12.92, ((im + 0.055) / 1.055) ** 2.4)
    y = lin @ np.array([0.2126, 0.7152, 0.0722])
    fg = y if foreground_y is None else y[y >= foreground_y]
    y = y / max(float(fg.mean()) if fg.size else 0.0, 1e-9)
    dst.parent.mkdir(parents=True, exist_ok=True)
    header = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
    with OpenEXR.File(header, {"Y": np.ascontiguousarray(y, dtype=np.float32)}) as f:
        f.write(str(dst))


def sign_legend(path: Path, lines: list[str], size: tuple[int, int], border: int) -> None:
    """White legend + border mask (1 = white sheeting) for a guide sign."""
    from PIL import Image, ImageDraw, ImageFont

    w, h = size
    im = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([border, border, w - border, h - border], radius=3 * border, outline=255, width=border)
    font_h = int(h * 0.8 / (len(lines) + 0.6))
    try:
        font = ImageFont.load_default(size=font_h)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    y = (h - font_h * len(lines) * 1.15) / 2
    for ln in lines:
        tw = d.textlength(ln, font=font)
        d.text(((w - tw) / 2, y), ln, fill=255, font=font)
        y += font_h * 1.15
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)


def rot_x(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


class Layout:
    """Lateral positions (x) of the carriageways; our lanes span [0, 3*LANE_W]."""

    right_edge = N_LANES * LANE_W
    right_paved = right_edge + RIGHT_SHOULDER
    rail_right = right_paved + 0.6
    median_l = -LEFT_SHOULDER - MEDIAN_W
    opp_inner = median_l - LEFT_SHOULDER
    opp_edge = opp_inner - N_LANES * LANE_W
    opp_paved = opp_edge - RIGHT_SHOULDER
    rail_left = opp_paved - 0.6

    @staticmethod
    def lane_center(lane: int) -> float:
        if lane >= 0:
            return (lane + 0.5) * LANE_W
        return Layout.opp_inner - (-lane - 0.5) * LANE_W


def terrain_height(x: np.ndarray, z: np.ndarray, edge: float, side: float) -> np.ndarray:
    """Flat 6 m verge -> shallow cut slope -> rolling hills, 0 at the paved edge."""
    d = np.clip(side * (x - edge) - 6.0, 0.0, None)
    hills = 14.0 * (1.0 - np.exp(-d / 160.0)) * (0.65 + 0.35 * np.sin(z / 140.0 + 1.3 * side))
    return 0.06 * np.minimum(d, 12.0) + hills


def terrain_mesh(edge: float, side: float, far: float, tile: float, seed: int):
    xs = edge + side * np.concatenate([np.linspace(0, 46, 24), np.geomspace(50, far, 30)])
    zs = np.concatenate([np.linspace(ROAD_Z0 - 60, 400, 70), np.geomspace(410, 4000, 40)])
    X, Z = np.meshgrid(xs, zs)
    Y = terrain_height(X, Z, edge, side) - 0.02
    P = np.stack([X, Y, Z], -1).reshape(-1, 3)
    nx, nz = len(xs), len(zs)
    t = []
    for j in range(nz - 1):
        for i in range(nx - 1):
            a, b, c, d = j * nx + i, j * nx + i + 1, (j + 1) * nx + i, (j + 1) * nx + i + 1
            t += [(a, c, b), (b, c, d)] if side > 0 else [(a, b, c), (b, d, c)]
    uv = P[:, [0, 2]] / tile
    return P, np.array(t), uv


def _sanitize_car_material(body_lines: list[str], min_alpha: float = hmat.PAINT_ALPHA) -> list[str]:
    """Raise near-mirror roughness on imported car asset materials so point-light headlamps
    do not produce delta or near-delta fireflies."""
    text = "\n".join(body_lines)
    if not any(t in text for t in ("coateddiffuse", "conductor", "coatedconductor")):
        return body_lines
    remap = not bool(re.search(r'"bool remaproughness"\s*\[?\s*false\s*\]?', text))
    floor = min_alpha**2 if remap else min_alpha

    def _clamp(m: re.Match) -> str:
        key, val = m.group(1), float(m.group(2))
        return f'"{key}" [ {max(val, floor):g} ]'

    text = re.sub(
        r'"(float (?:(?:u|v|interface\.|conductor\.)?roughness))"\s*\[?\s*([0-9.eE+-]+)\s*\]?',
        _clamp,
        text,
    )
    if '"conductor"' in text and "roughness" not in text:
        text += f'\n"float roughness" [ {floor:g} ]'
    return text.splitlines()


def car_include(info: dict, raw_dir: Path, out_dir: Path, inst: str, paint_spd: str, length_m: float) -> list[str]:
    """pbrt lines for one car instance (materials renamed per instance, roles overridden)."""
    roles = info.get("roles", {})
    role_of = {m: r for r, ms in roles.items() for m in ms}
    lines = []
    for name, body in info["materials"].items():
        role = role_of.get(name)
        mn = f"{inst}:{name}"
        if role == "paint":
            lines += [
                f'MakeNamedMaterial "{mn}"',
                '    "string type" "coateddiffuse"',
                f'    "spectrum reflectance" "{paint_spd}"',
                f'    "float roughness" [{hmat.PAINT_ALPHA}]',
                '    "float thickness" [0.04]',
                '    "bool remaproughness" false',
            ]
        elif role == "glass":
            lines += [f'MakeNamedMaterial "{mn}"', '    "string type" "dielectric"', '    "float eta" [1.52]']
        elif role == "tire":
            lines += [
                f'MakeNamedMaterial "{mn}"',
                '    "string type" "coateddiffuse"',
                '    "spectrum reflectance" "spd/rubber.spd"',
                '    "float roughness" [0.45]',
            ]
        else:
            floor = hmat.TRIM_ALPHA if role == "trim" else hmat.PAINT_ALPHA
            body_lines = _sanitize_car_material(body.splitlines(), floor)
            for i, ln in enumerate(body_lines):
                if '"string materials"' in ln:
                    for other in info["materials"]:
                        ln = ln.replace(f'"{other}"', f'"{inst}:{other}"')
                    body_lines[i] = ln
            lines += [f'MakeNamedMaterial "{mn}"'] + ["    " + ln for ln in body_lines]
    lo, hi = np.array(info["bbox_min"]), np.array(info["bbox_max"])
    s = length_m / float(hi[0] - lo[0])
    cx, cz = 0.5 * (lo[0] + hi[0]), 0.5 * (lo[2] + hi[2])
    lines += [f"Scale {_f(s)} {_f(s)} {_f(s)}", f"Translate {_f(-cx)} {_f(-lo[1])} {_f(-cz)}"]
    for sh in info["shapes"]:
        ply = os.path.relpath(raw_dir / sh["ply"], out_dir)
        lines += [f'NamedMaterial "{inst}:{sh["material"]}"', f'Shape "plymesh" "string filename" "{ply}"']
    return lines


_MATERIAL_REF = re.compile(r'"@:([^"]+)"')


def _statements(lines: list[str]) -> list[list[str]]:
    out: list[list[str]] = []
    for ln in lines:
        if out and ln[:1].isspace():
            out[-1].append(ln)
        else:
            out.append([ln])
    return out


def _parse_car_body(inst: str, lines: list[str]) -> tuple[dict[str, str], tuple, tuple] | None:
    """(materials as instance-free text, leading transforms, (material, shape) pairs), or ``None`` if the
    body holds anything but per-instance materials, leading transforms and NamedMaterial + Shape pairs."""
    mats: dict[str, str] = {}
    xf: list[str] = []
    shapes: list[tuple[str, str]] = []
    current = None
    prefix = f'"{inst}:'
    for st in _statements(lines):
        head = st[0]
        if head.startswith("MakeNamedMaterial") and head.startswith(f"MakeNamedMaterial {prefix}") and not shapes:
            name = head.split('"')[1][len(inst) + 1 :]
            mats[name] = "\n".join(st).replace(prefix, '"@:')
        elif head.split(" ", 1)[0] in ("Scale", "Translate", "Rotate") and len(st) == 1 and not shapes:
            xf.append(head)
        elif head.startswith(f"NamedMaterial {prefix}") and len(st) == 1:
            current = head.split('"')[1][len(inst) + 1 :]
        elif head.startswith("Shape ") and current is not None:
            shapes.append((current, "\n".join(st)))
        else:
            return None
    return mats, tuple(xf), tuple(shapes)


def _shared_material(m: str, same: set[str], mats: dict[str, str], seen: set[str]) -> bool:
    """``m`` and every material it refers to are identical across the group (adds them to ``seen``)."""
    if m not in same:
        return False
    if m in seen:
        return True
    seen.add(m)
    return all(_shared_material(r, same, mats, seen) for r in _MATERIAL_REF.findall(mats[m]) if r != m)


def instance_car_bodies(bodies: dict[str, list[str]]) -> tuple[list[str], dict[str, list[str]]]:
    """Shares the geometry of identical car models through ``ObjectBegin``/``ObjectInstance``.

    Cars whose transforms and shape lists match form a group. A shape goes into the group's object when its
    material (and every material a mix of it refers to) is the same in every car of the group up to the
    instance prefix; paint and anything else that differs stays per car. Returns the object definitions (to
    emit at world level before the cars) and the rewritten bodies; other bodies are returned unchanged."""
    parsed = {i: p for i, b in bodies.items() if (p := _parse_car_body(i, b)) is not None}
    groups: dict[tuple, list[str]] = defaultdict(list)
    for inst, (_, xf, shapes) in parsed.items():
        if shapes:
            groups[(xf, shapes)].append(inst)
    defs: list[str] = []
    out = dict(bodies)
    for (xf, shapes), insts in groups.items():
        if len(insts) < 2:
            continue
        mats = [parsed[i][0] for i in insts]
        same = {m for m in mats[0] if all(mt.get(m) == mats[0][m] for mt in mats[1:])}
        need: set[str] = set()
        shared = [k for k, (m, _) in enumerate(shapes) if _shared_material(m, same, mats[0], need)]
        if not shared:
            continue
        obj = f"{insts[0]}:shared"
        defs += ["AttributeBegin", "Identity"]
        defs += [t.replace('"@:', f'"{obj}:') for m, t in mats[0].items() if m in need]  # mixes after parts
        defs += [f'ObjectBegin "{obj}"', *xf]
        for k in shared:
            defs += [f'NamedMaterial "{obj}:{shapes[k][0]}"', shapes[k][1]]
        defs += ["ObjectEnd", "AttributeEnd"]
        keep = [k for k in range(len(shapes)) if k not in set(shared)]
        for inst in insts:
            body = [mats_text.replace('"@:', f'"{inst}:') for mats_text in parsed[inst][0].values()]
            body += [f'ObjectInstance "{obj}"', *xf]
            for k in keep:
                body += [f'NamedMaterial "{inst}:{shapes[k][0]}"', shapes[k][1]]
            out[inst] = body
    return defs, out


def write_car_includes(L: list[str], at: int, bodies: dict[str, list[str]], car_dir: Path) -> None:
    """Writes ``car_dir/<inst>.pbrt`` for every body, sharing repeated models (``instance_car_bodies``);
    the object definitions go into ``L`` at index ``at``, before the cars' ``Include`` lines."""
    defs, bodies = instance_car_bodies(bodies)
    for inst, body in bodies.items():
        (car_dir / f"{inst}.pbrt").write_text("\n".join(body) + "\n")
    L[at:at] = defs


def proxy_car(paint_spd: str, inst: str) -> list[str]:
    """Box-and-cylinder stand-in (front towards +z, ground at y=0) when car assets are absent."""
    out = [
        f'MakeNamedMaterial "{inst}:paint" "string type" "coateddiffuse" "spectrum reflectance" "{paint_spd}"'
        f' "float roughness" [{hmat.PAINT_ALPHA}] "bool remaproughness" false',
        f'MakeNamedMaterial "{inst}:glass" "string type" "dielectric" "float eta" [1.52]',
        f'MakeNamedMaterial "{inst}:tire" "string type" "diffuse" "spectrum reflectance" "spd/rubber.spd"',
        f'NamedMaterial "{inst}:paint"',
        *mesh(*box(0, 0.3, 0, 1.8, 0.75, 4.6)),
        f'NamedMaterial "{inst}:glass"',
        *mesh(*box(0, 1.05, -0.2, 1.6, 0.45, 2.4)),
        f'NamedMaterial "{inst}:tire"',
    ]
    for wx in (-0.78, 0.78):
        for wz in (-1.45, 1.45):
            out += [
                "AttributeBegin",
                f"Translate {wx - 0.11} 0.32 {wz}",
                "Rotate 90 0 1 0",
                'Shape "cylinder" "float radius" [0.32] "float zmin" [0] "float zmax" [0.22]',
                "AttributeEnd",
            ]
    return out


def vegetation_object(
    name: str, info: dict, raw_dir: Path, out_dir: Path, plants: list[dict] | None = None
) -> list[str]:
    """One pbrt object for the whole file, or with ``plants`` (``plant_variants.split``) materials plus
    one object ``<name>#<k>`` per plant."""
    out = [] if plants else [f'ObjectBegin "{name}"']
    for k, m in enumerate(info["materials"]):
        mn = f"{name}:{k}"
        tex = m.get("base_color_texture")
        leafy = any(w in m["name"].lower() for w in ("leaf", "leaves", "shrub", "grass"))
        if tex and leafy:
            lum = out_dir / "textures" / f"{name}_{k}_leaflum.exr"
            luminance_texture(raw_dir / tex, lum, size=512, foreground_y=LEAF_BACKGROUND_Y)
            out += [
                f'Texture "{mn}:lum" "float" "imagemap" "string filename" "{os.path.relpath(lum, out_dir)}"',
                f'Texture "{mn}:r" "spectrum" "scale" "spectrum tex" "spd/leaf_reflectance.spd"'
                f' "texture scale" "{mn}:lum"',
                f'Texture "{mn}:t" "spectrum" "scale" "spectrum tex" "spd/leaf_transmittance.spd"'
                f' "texture scale" "{mn}:lum"',
                f'MakeNamedMaterial "{mn}" "string type" "diffusetransmission"'
                f' "texture reflectance" "{mn}:r" "texture transmittance" "{mn}:t"',
            ]
        elif tex:
            rel = os.path.relpath(raw_dir / tex, out_dir)
            out += [
                f'Texture "{mn}:c" "spectrum" "imagemap" "string filename" "{rel}" "string encoding" "sRGB"',
                f'MakeNamedMaterial "{mn}" "string type" "diffuse" "texture reflectance" "{mn}:c"',
            ]
        else:
            out.append(f'MakeNamedMaterial "{mn}" "string type" "diffuse" "spectrum reflectance" "spd/bark.spd"')

    def shape_lines(idx) -> list[str]:
        lines = []
        for sh in (info["shapes"][k] for k in idx):
            lines += [
                f'NamedMaterial "{name}:{sh["material"]}"',
                f'Shape "plymesh" "string filename" "{sh["ply_rel"]}"',
            ]
        return lines

    if not plants:
        return out + shape_lines(range(len(info["shapes"]))) + ["ObjectEnd"]
    for k, pl in enumerate(plants):
        out += [f'ObjectBegin "{name}#{k}"', *shape_lines(pl["shapes"]), "ObjectEnd"]
    return out


def coat_vegetation(coat, lines: list[str], vid: str, scale: float) -> list[str]:
    """Snow coat per pbrt object: a whole-file object, or each split plant ``<vid>#<k>`` on its own."""
    if lines and lines[0].startswith("ObjectBegin"):
        return coat.lines(lines, vid, scale)
    k0 = next((i for i, ln in enumerate(lines) if ln.startswith("ObjectBegin")), len(lines))
    prelude, out, k = lines[:k0], list(lines[:k0]), 0
    while k0 < len(lines):
        k1 = lines.index("ObjectEnd", k0) + 1
        out += coat.lines(prelude + lines[k0:k1], f"{vid}#{k}", scale)[len(prelude) :]
        k0, k = k1, k + 1
    return out


def add_camera_args(ap: argparse.ArgumentParser, fov: float = 31.0, focus_distance: float = 25.0) -> None:
    """Camera / lens options shared with the other road-scene builders (tools/build_tunnel_scene.py)."""
    ap.add_argument("--camera", choices=("perspective", "pinhole", "thinlens", "realistic"), default="pinhole")
    ap.add_argument(
        "--lens-dispersion",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Glass dispersion for realistic lenses with a <lens>.glass.yaml sidecar (needs the patched pbrt).",
    )
    ap.add_argument(
        "--lens-dispersion-split",
        action="store_true",
        help="With --lens-dispersion, trace all 4 wavelengths of each pixel sample through the lens "
        "(about 4x render time, far less colour noise) instead of the hero wavelength only.",
    )
    ap.add_argument("--lensfile", default=DEFAULT_REALISTIC_LENSFILE)
    ap.add_argument("--aperture-diameter-mm", type=float, default=4.0)
    ap.add_argument(
        "--focus-distance", type=float, default=focus_distance, help="Focus distance [m] (realistic/thinlens)."
    )
    ap.add_argument("--film-diagonal-mm", type=float, default=25.0, help="Realistic camera film diagonal.")
    ap.add_argument("--fov", type=float, default=fov, help="Pinhole/thinlens fov [deg] (shorter image axis).")
    ap.add_argument("--thinlens-lens-radius", type=float, default=0.0)


def add_film_args(ap: argparse.ArgumentParser, *, xres: int, yres: int, pixelsamples: int) -> None:
    ap.add_argument("--xres", type=int, default=xres)
    ap.add_argument("--yres", type=int, default=yres)
    ap.add_argument("--pixelsamples", type=int, default=pixelsamples)
    ap.add_argument("--film", choices=("spectral", "rgb"), default="spectral")
    ap.add_argument("--spectral-nbuckets", type=int, default=32)
    ap.add_argument("--spectral-lambda-min", type=float, default=360.0)
    ap.add_argument("--spectral-lambda-max", type=float, default=830.0)
    ap.add_argument("--step-nm", type=float, default=5.0)
    ap.add_argument(
        "--film-lambda-min",
        type=float,
        default=None,
        help="Film (rendered) band [nm]; default --spectral-lambda-min. Spectra keep the full grid.",
    )
    ap.add_argument("--film-lambda-max", type=float, default=None, help="default --spectral-lambda-max.")


def film_band(args: argparse.Namespace) -> tuple[float, float]:
    lo = args.spectral_lambda_min if args.film_lambda_min is None else args.film_lambda_min
    hi = args.spectral_lambda_max if args.film_lambda_max is None else args.film_lambda_max
    if not args.spectral_lambda_min <= lo < hi <= args.spectral_lambda_max:
        raise SystemExit(
            f"film band {lo:g}-{hi:g} nm must lie inside the spectra grid "
            f"{args.spectral_lambda_min:g}-{args.spectral_lambda_max:g} nm"
        )
    return float(lo), float(hi)


def film_lines(args: argparse.Namespace, film_out: str) -> list[str]:
    film = [
        f'Film "{args.film}"',
        f'    "string filename" ["{film_out}"]',
        f'    "integer xresolution" [{args.xres}]',
        f'    "integer yresolution" [{args.yres}]',
        '    "bool savefp16" false',
    ]
    if args.film == "spectral":
        film += [
            f'    "integer nbuckets" [{args.spectral_nbuckets}]',
            f'    "float lambdamin" [{_f(film_band(args)[0])}]',
            f'    "float lambdamax" [{_f(film_band(args)[1])}]',
        ]
    if args.camera == "realistic":
        film.append(f'    "float diagonal" [{_f(args.film_diagonal_mm)}]')
    return film


def camera_lines(args: argparse.Namespace, repo: Path, out_dir: Path) -> list[str]:
    """The pbrt ``Camera`` statement (plus lens-glass dispersion lines for ``realistic``)."""
    camera_kind = "pinhole" if args.camera == "perspective" else args.camera
    if camera_kind == "pinhole":
        return [f'Camera "perspective" "float fov" [{_f(args.fov)}]']
    if camera_kind == "thinlens":
        return [
            f'Camera "perspective" "float fov" [{_f(args.fov)}] "float lensradius" [{_f(args.thinlens_lens_radius)}]'
            f' "float focaldistance" [{_f(args.focus_distance)}]'
        ]
    lens = (repo / args.lensfile).resolve()
    if not lens.is_file():
        raise FileNotFoundError(f"realistic camera: lens file not found: {lens}")
    return [
        f'Camera "realistic" "string lensfile" ["{os.path.relpath(lens, out_dir)}"]'
        f' "float aperturediameter" [{_f(args.aperture_diameter_mm)}]'
        f' "float focusdistance" [{_f(args.focus_distance)}]',
        *pbrt_camera_lines(lens, getattr(args, "lens_dispersion", True), getattr(args, "lens_dispersion_split", False)),
    ]


def sun_world(sun_l: np.ndarray, sun_azimuth: float) -> tuple[float, np.ndarray]:
    """Sky-map rotation [deg] about +y and world sun direction for a sky-map sun direction ``sun_l``."""
    s0 = rot_x(-90.0) @ sun_l
    az0 = math.degrees(math.atan2(s0[0], s0[2]))
    sky_rot = sun_azimuth - az0
    return sky_rot, rot_y(sky_rot) @ s0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-root", type=Path, default=root)
    ap.add_argument("--out-dir", type=Path, default=None, help="default: scenes/generated/highway")
    ap.add_argument("--asset-manifest", type=Path, default=None, help="default: config/highway_assets.yaml")
    ap.add_argument("--allow-missing-assets", action="store_true", help="Fall back to proxies when not fetched.")
    ap.add_argument("--sky", choices=sorted(SKIES), default="kloofendal_43d_clear")
    ap.add_argument("--sun-elevation", type=float, default=45.0, help="Sun elevation [deg] for --sky analytic.")
    ap.add_argument(
        "--sky-spectrum",
        choices=("rgb", "daylight"),
        default="rgb",
        help="daylight: render the sky map as CIE-daylight-basis spectra (pbrt patch); --sky hosek always does.",
    )
    ap.add_argument("--turbidity", type=float, default=3.0, help="Atmospheric turbidity for --sky hosek (1-10).")
    ap.add_argument(
        "--prague-dataset",
        type=Path,
        default=None,
        help="Prague sky model dataset file for --sky prague (download it yourself; default $OPEN_CAM_PRAGUE_DATASET).",
    )
    ap.add_argument(
        "--prague-visibility-km",
        type=float,
        default=59.4,
        help="Ground-level visibility [km] for --sky prague (dataset range 20-131.8).",
    )
    ap.add_argument(
        "--sun-azimuth", type=float, default=140.0, help="Sun azimuth [deg] from the road direction, + = right."
    )
    ap.add_argument(
        "--global-illuminance-lux",
        type=float,
        default=None,
        help="Override the horizontal (sun + sky) illuminance at the road; default: clear-sky model.",
    )
    ap.add_argument(
        "--road",
        choices=(*ROAD_SURFACES, "plain"),
        default="asphalt031",
        help="Road texture (ambientCG CC0); asphalt031/asphalt026c/asphalt023s/asphalt030/asphalt021 are asphalt, "
        "concrete046 is concrete pavement, pavingstones070/128 are setts and block paving.",
    )
    ap.add_argument(
        "--road-detile",
        choices=("auto", "off"),
        default="auto",
        help="Break up the texture repeat of --road when road wear is off: asphalt and concrete046 are "
        f"re-synthesised into a {TILE_M:g} m tile (concrete without rotation, so its form marks stay aligned); "
        f"concrete and paving also get a mean-1 {TONE_TILE_M:g} m tonal mask. off: plain texture repeat.",
    )
    ap.add_argument(
        "--verge",
        choices=VERGE_SURFACES,
        default="grass004",
        help="Ground texture for the verges and embankments: grass, grey gravel or sandy soil.",
    )
    ap.add_argument(
        "--road-wear",
        choices=("none", *WEAR_LEVELS),
        default=None,
        help="Seeded road ageing (asphalt roads only; default: moderate on asphalt, none otherwise).",
    )
    ap.add_argument("--road-wear-seed", type=int, default=None, help="Road-wear seed (default: --seed, else 7).")
    ap.add_argument(
        "--road-rtable",
        default=None,
        help="Road r-table CSV or name in config/road_rtables (pbrt roadrtable asphalt; needs --road-wear none).",
    )
    ap.add_argument("--road-wear-texel-m", type=float, default=0.02, help="Wear-map texel size [m].")
    ap.add_argument("--traffic", choices=("default", "none"), default="default")
    ap.add_argument("--proxy-cars", action="store_true", help="Use box proxies instead of the CC0 car models.")
    ap.add_argument("--vegetation", choices=("full", "shrubs", "none"), default="full")
    ap.add_argument(
        "--seed", type=int, default=None, help="Scene-variety seed (tools/highway_variety.py); default: fixed scene."
    )
    add_camera_args(ap)
    ap.add_argument("--cam-height", type=float, default=1.35, help="Camera height above the road [m].")
    ap.add_argument("--cam-lane", type=int, default=1, help="Ego lane (0 = leftmost).")
    ap.add_argument("--cam-pitch", type=float, default=-1.5, help="Camera pitch [deg], negative = down.")
    add_film_args(ap, xres=1280, yres=720, pixelsamples=256)
    ap.add_argument("--maxdepth", type=int, default=8)
    ap.add_argument(
        "--sampler",
        choices=("pmj02bn", "zsobol"),
        default="pmj02bn",
        help="pbrt pixel sampler. pmj02bn reaches zsobol's per-band noise in about 0.7-0.8x the time on "
        "the day and night highway (docs/HIGHWAY_SCENES.md); works best at power-of-4 --pixelsamples.",
    )
    ap.add_argument(
        "--regularize",
        action="store_true",
        help="pbrt path regularization: roughens smooth surfaces after the first non-specular bounce. Less noise on glass/mirror-to-diffuse light, but biased (see docs/HIGHWAY_SCENES.md).",
    )
    ap.add_argument(
        "--lamp-regularize",
        type=float,
        default=0.0,
        metavar="ALPHA",
        help='pbrt "lampregularize" (patch 0036): after the first non-specular bounce, point lamps are evaluated '
        "against glossy lobes roughened to this GGX alpha, which removes much of the speckle that headlamp "
        "highlights on car paint and trim leave in a wet road. Biased (the highlight is blurred; "
        "docs/HIGHWAY_SCENES.md). Default 0 (off, unbiased); for clean night figures merge several seeds "
        "(tools/merge_seeds.py) instead. Not used with --guiding.",
    )
    ap.add_argument(
        "--guiding",
        action="store_true",
        help='Open PGL path guiding (pbrt "guidedpath", patch 0031; unbiased, removes the night wet-road '
        "speckle tail; docs/PATH_GUIDING.md). Needs PBRT_OPENPGL=1 tools/build_pbrt.sh. Ignored with a "
        "warning when the scene needs volpath (haze, spray, windscreen).",
    )
    ap.add_argument(
        "--light-layers",
        action="store_true",
        help="also write the scene as two light layers, rear signal lamps and the rest, rendered and "
        "summed by tools/light_layers.py (same expectation; less rear-lamp noise per render time, and the "
        'rear lamps can be re-weighted after rendering; docs/HIGHWAY_SCENES.md, "Light layers").',
    )
    ap.add_argument("--film-output", default=None, help="default: out/highway_spectral.exr (or out/highway.exr)")
    night.add_night_args(ap)
    atmosphere.add_cli_args(ap)
    backdrop.add_cli_args(ap)
    highway_incar.add_args(ap)
    variety.add_arguments(ap)
    wet.add_args(ap)
    rain.add_args(ap)
    snow.add_args(ap)
    hmat.add_arguments(ap)
    sign_scene.add_args(ap)
    vru.add_args(ap)
    swir.add_args(ap)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:  # noqa: C901 (linear scene assembly)
    args = parse_args(argv)
    sign_scene.check_args(args)
    repo = args.repo_root.resolve()
    out_dir = (args.out_dir or repo / "scenes" / "generated" / "highway").resolve()
    spd = out_dir / "spd"
    out_dir.mkdir(parents=True, exist_ok=True)
    amanifest = load_asset_manifest(args.asset_manifest or repo / "config" / "highway_assets.yaml")
    aroot = cache_root(repo, amanifest)
    used_assets: dict[str, dict] = {}
    fallbacks: list[str] = []

    def asset(aid: str | None) -> tuple[dict, Path] | None:
        if aid is None:
            return None
        p = aroot / "prepared" / aid / "prepared.json"
        if not p.is_file():
            if not args.allow_missing_assets:
                sys.exit(
                    f"error: asset {aid} not prepared ({p}); run tools/fetch_highway_assets.py {aid} "
                    "or pass --allow-missing-assets"
                )
            fallbacks.append(aid)
            return None
        info = json.loads(p.read_text())
        a = amanifest["assets"][aid]
        used_assets[aid] = {k: a.get(k) for k in ("title", "source", "author", "license", "license_note") if a.get(k)}
        return info, aroot / "raw" / aid

    # ---- spectra
    wl = np.arange(args.spectral_lambda_min, args.spectral_lambda_max + 1e-9, args.step_nm)

    def surface_reflectance(name: str, wl: np.ndarray) -> np.ndarray:
        r = reflectance(name, wl)
        if not swir.enabled(args):
            return r
        return swir.vegetation(name, wl, r) if name in swir.VEGETATION else swir.surface(name, wl, r)

    for name in SURFACES:
        write_spd(spd / f"{name}.spd", wl, surface_reflectance(name, wl))
    var = variety.resolve(args, CAR_MODELS, args.cam_lane)
    variety.activate(var)
    variety.write_paints(var, spd, wl, surface_reflectance, write_spd)
    mats = hmat.Materials(args, out_dir, wl, write_spd)
    mats.write_spectra()

    # ---- sun & sky
    sky_aid = SKIES[args.sky]
    sky_asset = asset(sky_aid)
    if sky_asset is not None:
        info, _ = sky_asset
        sun_l = np.array(info["sun_dir_light"])
        elev = float(info["sun_elevation_deg"])
        sky_ratio = float(info["sky_to_sun_horizontal_ratio"])
        sky_file = aroot / "prepared" / sky_aid / info["sky_equiarea"]
        sky_desc = f"Poly Haven HDRI {args.sky} (sun removed; RGB sky upsampled by pbrt)"
    else:
        if sky_aid is not None:
            print(f"warning: {sky_aid} not fetched, using analytic sky", file=sys.stderr)
        elev = float(args.sun_elevation)
        zs = math.radians(90.0 - elev)
        sun_l = np.array([math.sin(zs), 0.0, math.cos(zs)])
        sky_file = out_dir / "textures" / f"sky_cie12_{elev:.1f}.exr"
        if not sky_file.is_file() and args.sky not in ("hosek", "prague"):
            write_rgb_exr(sky_file, analytic_clear_sky(512, elev))
        sky_ratio = None
        sky_desc = "analytic CIE standard clear sky (type 12)"
    if (args.sky in ("hosek", "prague") or args.sky_spectrum != "rgb") and args.time_of_day != "day":
        raise SystemExit(
            "--sky hosek / prague / --sky-spectrum daylight are daytime skies; not supported with --time-of-day"
        )
    if swir.enabled(args) and args.time_of_day == "day" and args.sky not in ("hosek", "prague"):
        if args.sky_spectrum == "rgb":
            print("SWIR spectra: --sky-spectrum daylight (an RGB sky map is black above 830 nm)", file=sys.stderr)
        args.sky_spectrum = "daylight"
    sky_light = spectral_sky_light(args, sky_file, elev, out_dir, spd)
    if sky_light is not None:
        sky_file, sky_desc = sky_light["file"], sky_light["description"]
    sky_rot, sun_w = sun_world(sun_l, args.sun_azimuth)
    e_dn, e_diffuse = clear_sky_illuminance_lux(elev)
    sin_el = max(math.sin(math.radians(elev)), 1e-3)
    e_sky_h = sky_ratio * e_dn * sin_el if sky_ratio is not None else e_diffuse
    e_ref = e_dn * sin_el + e_sky_h
    if args.global_illuminance_lux is not None:
        k = float(args.global_illuminance_lux) / e_ref
        e_dn, e_sky_h, e_ref = e_dn * k, e_sky_h * k, float(args.global_illuminance_lux)
    sun_spd = solar_direct_spectrum(wl, elev)
    if swir.enabled(args):
        sun_spd = swir.sun_spectrum(wl, sun_spd)
    write_spd(spd / "sun.spd", wl, sun_spd)
    haze = atmosphere.params_from_args(args)
    rain_notes = rain.check_args(args)
    snow_notes = snow.check_args(args)
    asphalt_road = args.road == "plain" or ROAD_SURFACES[args.road].startswith("asphalt")
    if args.road_wear is None:
        args.road_wear = "moderate" if asphalt_road else "none"
    elif args.road_wear != "none" and not asphalt_road:
        raise SystemExit(f"--road-wear models asphalt ageing; use --road-wear none with --road {args.road}")
    wet.check_args(args, args.road_wear != "none")
    vru.check_args(args)
    if args.road_rtable and (args.road_wear != "none" or wet.enabled(args)):
        raise SystemExit("--road-rtable replaces the dry asphalt only: use it with --road-wear none and a dry road")
    atm = None
    if haze is not None and args.time_of_day != "day":
        atm = atmosphere.setup_scene_night(haze, args, wl=wl, spd_dir=spd, sources=night.natural_sources(args))
    elif haze is not None:
        atm = atmosphere.setup_scene(
            haze,
            args,
            wl=wl,
            spd_dir=spd,
            sky_rgb_equal_area=sky_light["rgb"] if sky_light else read_rgb_exr(sky_file),
            sun_spd=sun_spd,
            elev=elev,
            e_dn=e_dn,
            e_sky_h=e_sky_h,
            e_ref=e_ref,
        )
        e_dn, e_sky_h, e_ref = atm["e_dn"], atm["e_sky_h"], atm["e_ref"]

    # ---- film & camera
    film_out = args.film_output or ("out/highway_spectral.exr" if args.film == "spectral" else "out/highway.exr")
    film = film_lines(args, film_out)
    camera_kind = "pinhole" if args.camera == "perspective" else args.camera
    cam_x = Layout.lane_center(args.cam_lane)
    eye = np.array([cam_x, args.cam_height, 0.0])
    target = eye + 100.0 * np.array([0.0, math.tan(math.radians(args.cam_pitch)), 1.0])
    integrator, maxdepth = ("volpath", atm["maxdepth"]) if atm else ("path", args.maxdepth)
    if args.spray and integrator == "path":
        integrator = "volpath"
    if atm and not args.windscreen_outside_medium:
        args.windscreen_outside_medium = "haze"
    fx = highway_incar.InCarEffects(args, repo)
    integrator = fx.integrator(integrator)
    if args.guiding:
        if args.regularize:
            raise SystemExit("--guiding and --regularize can't be combined (guidedpath is unbiased)")
        if integrator == "path":
            integrator = "guidedpath"
        else:
            print(f"warning: --guiding ignored: this scene needs {integrator} (participating media)", file=sys.stderr)
    lamp_regularize = args.lamp_regularize
    if not 0.0 <= lamp_regularize <= 1.0:
        raise SystemExit("--lamp-regularize must be in [0, 1]")
    if integrator == "guidedpath":
        if args.lamp_regularize:
            raise SystemExit("--guiding and --lamp-regularize can't be combined (guidedpath is unbiased)")
        lamp_regularize = 0.0
    L = [
        "# Generated by tools/build_highway_scene.py — do not hand-edit.",
        'ColorSpace "srgb"',
        f'Sampler "{args.sampler}" "integer pixelsamples" [{args.pixelsamples}]',
        f'Integrator "{integrator}" "integer maxdepth" [{maxdepth}]'
        + (' "bool regularize" true' if args.regularize else "")
        + (f' "float lampregularize" [{lamp_regularize:g}]' if lamp_regularize > 0 else ""),
        'PixelFilter "box" "float xradius" [0.5] "float yradius" [0.5]',
        *film,
        *fx.film_lines(),
        *fx.camera_transform_lines(eye, target),
        *(atm["camera_lines"] if atm else []),
    ]
    L += camera_lines(args, repo, out_dir)
    L[-1] += fx.shutter_params()
    if atm:
        L += atm["medium_lines"]

    L += ["", "WorldBegin", ""]
    day_lights = [
        f"# Sun: elevation {elev:.2f} deg, azimuth {args.sun_azimuth:.1f} deg, {e_dn:.0f} lux direct-normal",
        'LightSource "distant" "spectrum L" "spd/sun.spd"',
        f'    "float illuminance" [{_f(e_dn)}]',
        f'    "point3 from" [{_pts(sun_w)}] "point3 to" [0 0 0]',
        f"# Sky: {sky_desc}, {e_sky_h:.0f} lux on a horizontal plane",
        "AttributeBegin",
        f"    Rotate {_f(sky_rot)} 0 1 0",
        "    Rotate -90 1 0 0",
        f'    LightSource "infinite" "string filename" "{os.path.relpath(sky_file, out_dir)}"',
        *([f'        "spectrum L" [{sky_light["spectra"]}]'] if sky_light else []),
        f'        "float illuminance" [{_f(e_sky_h)}]',
        "AttributeEnd",
        "",
    ]
    nopts = night.resolve(args)
    nopts["exposure_window_s"] = (0.0, fx.t_int) if fx.animated else None  # flashing indicators (PWM)
    night_lighting = None
    if args.time_of_day == "day":
        L += day_lights
    else:
        natural, night_lighting = night.natural_light(args, out_dir, spd, atm["light_scale"] if atm else 1.0)
        if atm:
            night_lighting["natural_illuminance_lux"] = atm["e_ref"]  # under the medium (MC road model)
        L += natural

    # ---- road surface
    road_tex = None if args.road == "plain" else asset(f"tex_{args.road}")
    road_spd = f"spd/{ROAD_SURFACES.get(args.road, 'asphalt_aged')}.spd"
    tile = 1.0
    wear = None
    rtable = None
    if args.road_rtable:
        rtable = rt.load(rt.resolve(args.road_rtable))
        rt.warn_if_placeholder(rtable)
        write_spd(spd / "asphalt_aged_rtint.spd", wl, rt.tint_spectrum(reflectance("asphalt_aged", wl), wl))
    if args.road_wear != "none":
        lanes = [[(Layout.lane_center(s * i - (s < 0)), 0.6 + 0.2 * i) for i in range(N_LANES)] for s in (1, -1)]
        geom = {
            "x0": Layout.opp_paved,
            "x1": Layout.right_paved,
            "z0": ROAD_Z0,
            "z1": ROAD_Z1,
            "median_x": Layout.median_l + MEDIAN_W / 2,
            "period": 8 * (DASH + GAP),
            "carriageways": [
                (Layout.median_l + MEDIAN_W, Layout.right_paved, lanes[0]),
                (Layout.opp_paved, Layout.median_l, lanes[1]),
            ],
            "lane_lines": [x + s * k * LANE_W for s, x in ((1, 0.0), (-1, Layout.opp_inner)) for k in (1, 2)],
        }
        seed = args.road_wear_seed if args.road_wear_seed is not None else 7 if args.seed is None else args.seed
        wear = RoadWear(args.road_wear, seed, out_dir, geom, args.road_wear_texel_m)
        tiles = [(f"tex_{args.road}", *road_tex)] if road_tex is not None else []
        b_tex = asset("tex_asphalt033") if road_tex is not None else None
        tiles += [("tex_asphalt033", *b_tex)] if b_tex is not None else []
        L += wear.material_lines(wl, spd, tiles)
        tile = wear.tile_m
    elif road_tex is not None:
        info, raw = road_tex
        tile = float(info["tile_size_m"])
        lum = out_dir / "textures" / f"{args.road}_lum.exr"
        nmap = None
        tone = []
        if args.road_detile == "auto":
            dseed = args.road_wear_seed if args.road_wear_seed is not None else 7 if args.seed is None else args.seed
            tdir = out_dir / "textures" / "road_detile"
            if args.road not in STRUCTURED_ROADS:  # stochastic: re-synthesise; paving keeps its joint pattern
                lum, _, nmap = detiled_maps(f"tex_{args.road}", info, raw, tdir, dseed, rotate=asphalt_road)
                tile = TILE_M
            if not asphalt_road:
                s_uv = f"{tile / TONE_TILE_M:.8g}"
                tone = [
                    f'Texture "asphalt:tone" "float" "imagemap" "string filename"'
                    f' "{os.path.relpath(tonal_mask(tdir, dseed), out_dir)}" "float uscale" [{s_uv}] "float vscale" [{s_uv}]',
                    'Texture "asphalt:lum" "float" "scale" "texture tex" "asphalt:lum0" "texture scale" "asphalt:tone"',
                ]
        if nmap is None:  # not re-synthesised: the texture as it is
            luminance_texture(raw / info["maps"]["color"], lum)
            nmap = linear_normal_map(raw / info["maps"]["normal"], out_dir / "textures")
        L += [
            f'Texture "asphalt:lum{0 if tone else ""}" "float" "imagemap" "string filename"'
            f' "{os.path.relpath(lum, out_dir)}"',
            *tone,
            f'Texture "asphalt" "spectrum" "scale" "spectrum tex" "{road_spd}" "texture scale" "asphalt:lum"',
            *(
                [
                    'MakeNamedMaterial "asphalt" "string type" "coateddiffuse" "texture reflectance" "asphalt"',
                    '    "float roughness" [0.35] "float thickness" [0.001]',
                ]
                if rtable is None
                else [
                    'Texture "asphalt:rtint" "spectrum" "scale" "spectrum tex" "spd/asphalt_aged_rtint.spd"'
                    ' "texture scale" "asphalt:lum"',
                    *rt.material_lines("asphalt", rtable, '"texture tint" "asphalt:rtint"'),
                ]
            ),
            f'    "string normalmap" "{os.path.relpath(nmap, out_dir)}"',
        ]
    elif rtable is not None:
        L += rt.material_lines("asphalt", rtable, '"spectrum tint" "spd/asphalt_aged_rtint.spd"')
    else:
        L.append(
            f'MakeNamedMaterial "asphalt" "string type" "coateddiffuse" "spectrum reflectance" "{road_spd}"'
            ' "float roughness" [0.35] "float thickness" [0.001]'
        )
    grass_tex = asset(f"tex_{args.verge}")
    verge_spd = f"spd/{VERGE_SURFACES[args.verge]}.spd"
    gtile = 1.5
    if grass_tex is not None:
        info, raw = grass_tex
        gtile = float(info["tile_size_m"])
        lum = out_dir / "textures" / f"{args.verge}_lum.exr"
        luminance_texture(raw / info["maps"]["color"], lum)
        L += [
            f'Texture "grass:lum" "float" "imagemap" "string filename" "{os.path.relpath(lum, out_dir)}"',
            f'Texture "grass" "spectrum" "scale" "spectrum tex" "{verge_spd}" "texture scale" "grass:lum"',
            'MakeNamedMaterial "grass" "string type" "diffuse" "texture reflectance" "grass"',
            f'    "string normalmap" "{os.path.relpath(linear_normal_map(raw / info["maps"]["normal"], out_dir / "textures"), out_dir)}"',
        ]
    else:
        L.append(f'MakeNamedMaterial "grass" "string type" "diffuse" "spectrum reflectance" "{verge_spd}"')
    L += [
        'MakeNamedMaterial "grass_far" "string type" "diffuse" "spectrum reflectance" "spd/grass.spd"',
        *(
            variety.barrier_materials(var, asset, out_dir, wl, write_spd, luminance_texture)
            or [
                'MakeNamedMaterial "concrete" "string type" "diffuse" "spectrum reflectance" "spd/concrete.spd"',
                # Weathered hot-dip galvanised steel: zinc-oxide patina, i.e. light grey with a rough sheen.
                'MakeNamedMaterial "galvanized" "string type" "coateddiffuse"'
                ' "spectrum reflectance" "spd/galvanized.spd" "float roughness" [0.3]',
            ]
        ),
        # Glass-bead road paint: diffuse binder under a rough clear interface (daytime look).
        'MakeNamedMaterial "paint_white" "string type" "coateddiffuse"'
        ' "spectrum reflectance" "spd/paint_road_white.spd" "float roughness" [0.3]',
        'MakeNamedMaterial "paint_yellow" "string type" "coateddiffuse"'
        ' "spectrum reflectance" "spd/paint_road_yellow.spd" "float roughness" [0.3]',
        'MakeNamedMaterial "sheet_white" "string type" "diffuse" "spectrum reflectance" "spd/sheeting_white.spd"',
        'MakeNamedMaterial "sheet_green" "string type" "diffuse" "spectrum reflectance" "spd/sheeting_green.spd"',
        'MakeNamedMaterial "sheet_black" "string type" "diffuse" "spectrum reflectance" "spd/sheeting_black.spd"',
        "",
    ]
    if nopts["retroreflective"]:
        L = night.replace_named_materials(L, night.retro_material_lines(spd, out_dir, wl))
    if sign_scene.enabled(args):
        L += sign_scene.material_lines(args, spd, out_dir, wl, nopts["retroreflective"])
    if nopts["dark"]:
        L = night.strip_normal_map(L)
        for name in ("rw:asphaltA", "rw:asphaltB") if wear is not None else ():
            L = night.strip_normal_map(L, name)
    spray_meta = None
    L += fx.vms_lines(out_dir, wl, Layout.right_paved)
    paved = [
        (Layout.median_l, Layout.right_paved, ROAD_Z0, ROAD_Z1),
        (Layout.opp_paved, Layout.median_l, ROAD_Z0, ROAD_Z1),
    ]
    p, t = quads_mesh(wet.road_rects(paved, args), 0.0)
    L += ['NamedMaterial "asphalt"', *mesh(p, t, p[:, [0, 2]] / tile), ""]

    # ---- markings (US: yellow left edge, broken white lane lines, solid white right edge)
    def dashes(xc: float, w: float) -> list[tuple[float, float, float, float]]:
        z, out = ROAD_Z0 + 2.0, []
        while z < ROAD_Z1:
            out.append((xc - w / 2, xc + w / 2, z, min(z + DASH, ROAD_Z1)))
            z += DASH + GAP
        return out

    white, yellow = [], []
    for side, inner, edge in ((1, 0.0, Layout.right_edge), (-1, Layout.opp_inner, Layout.opp_edge)):
        yellow.append((min(inner, inner + side * 0.15), max(inner, inner + side * 0.15), ROAD_Z0, ROAD_Z1))
        white.append((min(edge, edge - side * 0.2), max(edge, edge - side * 0.2), ROAD_Z0, ROAD_Z1))
        for k in (1, 2):
            white += dashes(inner + side * k * LANE_W, 0.15)
    for mat, rects in (("paint_white", white), ("paint_yellow", yellow)) if wear is None else ():
        seg = DASH + GAP  # split solid lines: 1.5 km sliver triangles render too dark in pbrt
        rects = [(x0, x1, z, min(z + seg, z1)) for x0, x1, z0, z1 in rects for z in np.arange(z0, z1, seg)]
        p, t = quads_mesh(rects, 0.004)
        L += [f'NamedMaterial "{mat}"', *mesh(p, t), ""]
    if wear is not None:
        L += wear.marking_lines(white, yellow, DASH, GAP, mesh, variety.place, nopts["retroreflective"])

    # ---- concrete median barrier (single-slope ~ Jersey profile, 0.81 m tall)
    jersey = [(-0.30, 0.0), (-0.28, 0.08), (-0.18, 0.33), (-0.08, 0.81), (0.08, 0.81), (0.18, 0.33), (0.28, 0.08)]
    jersey.append((0.30, 0.0))
    p, t = extrude_profile(jersey, Layout.median_l + MEDIAN_W / 2 + LEFT_SHOULDER / 2 - 0.6, ROAD_Z0, ROAD_Z1)
    L += ['NamedMaterial "concrete"', *mesh(p, t), ""]

    # ---- W-beam guard rails with posts every 1.905 m
    wbeam = [(0.0, 0.43), (0.05, 0.47), (0.08, 0.53), (0.05, 0.58), (0.08, 0.64), (0.05, 0.70), (0.0, 0.74)]
    L.append('NamedMaterial "galvanized"')
    for x0, flip in ((Layout.rail_right, True), (Layout.rail_left, False)):
        p, t = extrude_profile(wbeam, x0, ROAD_Z0, ROAD_Z1, flip=flip)
        L += mesh(p, t)
        posts_p, posts_t = [], []
        for k, z in enumerate(np.arange(ROAD_Z0, 400.0, 1.905)):  # posts behind the beam
            bp, bt = box(x0 + (0.09 if flip else -0.09), -0.1, z, 0.15, 0.85, 0.1)
            posts_p.append(bp)
            posts_t.append(bt + 8 * k)
        L += mesh(np.concatenate(posts_p), np.concatenate(posts_t))
    L.append("")

    # ---- signs
    legend = out_dir / "textures" / "guide_sign.png"
    sign_legend(legend, ["Galway  12", "Athlone  48", "Dublin  135"], (1000, 520), 14)
    speed = out_dir / "textures" / "speed_sign.png"
    sign_legend(speed, ["SPEED", "LIMIT", "65"], (360, 480), 0)
    gx, gz = Layout.rail_right + 3.2, 140.0
    gw, gh, gy = 5.0, 2.6, 2.4
    L += [
        f'Texture "guide_legend" "float" "imagemap" "string filename" "{os.path.relpath(legend, out_dir)}"',
        'MakeNamedMaterial "guide_sign" "string type" "mix" "string materials" ["sheet_green" "sheet_white"]',
        '    "texture amount" "guide_legend"',
        f'Texture "speed_legend" "float" "imagemap" "string filename" "{os.path.relpath(speed, out_dir)}"',
        'MakeNamedMaterial "speed_sign" "string type" "mix" "string materials" ["sheet_white" "sheet_black"]',
        '    "texture amount" "speed_legend"',
    ]
    plates = [("guide_sign", gx, gz, gw, gh, gy), ("speed_sign", Layout.rail_right + 1.6, 60.0, 0.9, 1.2, 1.6)]
    if sign_scene.enabled(args):  # the --sign-set row replaces the procedural speed sign
        plates = plates[:1]
    for mat, cx, cz, w, h, y0 in plates:
        p = np.array([(cx - w / 2, y0, cz), (cx + w / 2, y0, cz), (cx + w / 2, y0 + h, cz), (cx - w / 2, y0 + h, cz)])
        uv = np.array([(0, 0), (1, 0), (1, 1), (0, 1)])
        L += [f'NamedMaterial "{mat}"', *mesh(p, np.array([(0, 2, 1), (0, 3, 2)]), uv)]
        L += ['NamedMaterial "galvanized"']
        for px in (cx - w * 0.3, cx + w * 0.3) if w > 2 else (cx,):
            L += mesh(*box(px, -0.1, cz + 0.08, 0.12, y0 + h * 0.9, 0.12))
    L.append("")
    L += mats.sign_lines(Layout.rail_right + 1.6, 95.0, mesh, box)
    sign_lines, sign_meta = sign_scene.scene_lines(
        args,
        amanifest,
        asset,
        aroot,
        out_dir,
        Layout.right_paved,
        mesh,
        box,
        lambda q: q if variety.WARP is None else variety.WARP.warp(q),
    )
    L += sign_lines

    # ---- verges + terrain (finely tessellated from the paved edge; no long thin triangles)
    L.append('NamedMaterial "grass"')
    for edge, side in ((Layout.right_paved, 1.0), (Layout.opp_paved, -1.0)):
        p, t, uv = terrain_mesh(edge, side, 3000.0, gtile, args.seed)
        L += mesh(p, t, uv)
    L += [
        'NamedMaterial "grass_far"',
        *mesh(*quads_mesh([(-8000, 8000, ROAD_Z1, 12000)], -0.15)),
        "",
    ]
    if backdrop.enabled(args):
        write_spd(spd / "forest_canopy.spd", wl, backdrop.forest_canopy_reflectance(wl))
        L += [
            *backdrop.pbrt_lines(
                mesh,
                cam_x,
                0.0,
                7 if args.seed is None else args.seed,
                "spd/forest_canopy.spd",
                "spd/snow_verge.spd" if args.snow != "none" else "spd/grass.spd",
            ),
            "",
        ]

    # ---- vegetation (instanced)
    rng = np.random.default_rng(7 if args.seed is None else args.seed)
    plant_rng = np.random.default_rng((7 if args.seed is None else args.seed) + 104729)
    veg_meta = []
    coat = snow.Coat(out_dir) if snow.coat_on(args) else None
    for vid, kind in var.species:
        if args.vegetation == "none" or (args.vegetation == "shrubs" and kind == "tree"):
            continue
        va = asset(vid)
        if va is None:
            continue
        info, raw = va
        prep = aroot / "prepared" / vid
        for sh in info["shapes"]:
            sh["ply_rel"] = os.path.relpath(prep / sh["ply"], out_dir)
        plants = plant_variants.split(vid, info, prep) if args.plant_variants == "split" else None
        if plants is not None and len(plants) < 2:
            plants = None
        vobj = vegetation_object(vid, info, raw, out_dir, plants)
        if coat is not None:  # mean instance scale below: trees 2.6-3.8, shrubs 0.8-1.4
            vobj = coat_vegetation(coat, vobj, vid, (3.2 if kind == "tree" else 1.1) * var.species_scale(vid))
        L += vobj
        n_var = len(plants) if plants else 1  # one plant per placement: same plant count as the row
        n = 0
        for side, edge in ((1.0, Layout.right_paved), (-1.0, Layout.opp_paved)):
            z = 8.0 + rng.uniform(0, 10)
            while z < 900.0:
                if kind == "tree":
                    d = rng.uniform(10.0, 36.0) + (z / 900.0) * 30.0
                    s = rng.uniform(2.6, 3.8)
                    z += rng.uniform(9.0, 26.0) * var.species_spacing("tree") / n_var
                else:
                    d = rng.uniform(6.5, 12.0)
                    s = rng.uniform(0.8, 1.4)
                    z += rng.uniform(6.0, 22.0) * var.species_spacing("shrub") / n_var
                x = edge + side * d
                y = float(terrain_height(np.array(x), np.array(z), edge, side)) - 0.15
                L += [
                    "AttributeBegin",
                    *variety.place(x, y, z),
                    f"Rotate {_f(rng.uniform(0, 360))} 0 1 0",
                    f"Scale {_f(s * var.species_scale(vid))} {_f(s * var.species_scale(vid))} {_f(s * var.species_scale(vid))}",
                ]
                if plants:
                    k = int(plant_rng.integers(n_var))
                    c = plants[k]["centre"]
                    L += [f"Translate {_f(-c[0])} 0 {_f(-c[2])}", f'ObjectInstance "{vid}#{k}"']
                else:
                    L.append(f'ObjectInstance "{vid}"')
                L.append("AttributeEnd")
                n += 1
        veg_meta.append({"asset": vid, "instances": n, "plants_in_file": n_var})
    L.append("")

    # ---- traffic
    vru_cleared: list[dict] = []
    cars_meta = []
    if args.traffic != "none":
        car_dir = out_dir / "cars"
        car_dir.mkdir(exist_ok=True)
        traffic = var.traffic or DEFAULT_TRAFFIC
        traffic, vru_cleared = vru.clear_traffic(args, traffic)
        speeds = fx.car_speeds_kmh([c[0] for c in traffic])
        car_bodies: dict[str, list[str]] = {}
        car_l0 = len(L)
        for k, (lane, z, model, paint, yaw) in enumerate(traffic):
            if paint not in CAR_PAINTS and paint not in var.paints:
                raise ValueError(paint)
            inst = f"car{k:02d}"
            paint_spd = f"spd/carpaint_{paint}.spd"
            ca = None if args.proxy_cars else asset(model)
            heading = 0.0 if lane >= 0 else 180.0
            if ca is not None and variety.glb_spec(model) is not None:
                info, raw = ca
                body, yaw_model = variety.glb_vehicle_include(
                    model, info, aroot / "prepared" / model, raw, out_dir, inst, paint_spd, luminance_texture
                )
                yaw_model += heading
            elif ca is not None:
                info, raw = ca
                body = car_include(info, raw, out_dir, inst, paint_spd, amanifest["assets"][model]["length_m"])
                yaw_model = 90.0 + heading  # model front is -x
            else:
                body = variety.proxy_vehicle(model, paint_spd, inst, mesh, box) or proxy_car(paint_spd, inst)
                yaw_model = heading
            body = mats.car_body(body, var.paints.get(paint, (paint,))[0])
            if coat is not None:
                body = coat.lines(body, model)
            inc = car_dir / f"{inst}.pbrt"
            car_bodies[inst] = body
            motion, motion_meta = fx.car_lines(inst, lane, speeds[k], "\n".join(body))
            x = Layout.lane_center(lane)
            L += [
                "AttributeBegin",
                *variety.place(x, 0.0, z),
                *motion,
                f"Rotate {_f(yaw_model + yaw)} 0 1 0",
                f'Include "{os.path.relpath(inc, out_dir)}"',
                "AttributeEnd",
            ]
            cars_meta.append(
                {
                    "id": inst,
                    "model": model if ca else "proxy",
                    "paint": paint,
                    "lane": lane,
                    "distance_m": z,
                    **night.car_geometry(
                        info if ca else None,
                        amanifest["assets"][model].get("length_m", 4.6),
                        x,
                        heading + yaw,
                        (hv["length_m"], *variety._PROXY_WH[hv["cls"]])
                        if (hv := variety.HEAVY.get(model))
                        else variety.glb_size(model, info, aroot / "prepared" / model)
                        if ca and model in variety.CARS_GLB
                        else None,
                    ),
                }
            )
            if fx.animated:
                cars_meta[-1].update(motion_meta)
        write_car_includes(L, car_l0, car_bodies, car_dir)
        if args.spray:
            heavy = [m in variety.HEAVY for _, _, m, _, _ in traffic]
            v_spray = [v or wet.nominal_speed_kmh(c[0]) for v, c in zip(speeds, traffic)]  # static scene: lane speed
            spray, spray_meta = wet.spray_lines(
                cars_meta, v_spray, heavy, args, "haze" if atm else "", variety.place, float(eye[2])
            )
            L += spray

    vru_meta = None
    if vru.enabled(args):

        def parked_car(inst: str, model: str, paint: str) -> tuple[str, float]:
            paint_spd = f"spd/carpaint_{paint}.spd"
            ca = None if args.proxy_cars else asset(model)
            if ca is not None:
                body = car_include(*ca, out_dir, inst, paint_spd, amanifest["assets"][model]["length_m"])
                yaw_model = 90.0
            else:
                body, yaw_model = proxy_car(paint_spd, inst), 0.0
            inc = out_dir / "cars" / f"{inst}.pbrt"
            inc.parent.mkdir(exist_ok=True)
            inc.write_text("\n".join(mats.car_body(body, paint)) + "\n")
            return os.path.relpath(inc, out_dir), yaw_model

        vru_spectra = vru.write_spectra(args, spd, wl, write_spd, reflectance)
        reflex = vru.reflector_material_lines(spd, out_dir, wl) if nopts["retroreflective"] else None
        vru_lines, vru_meta = vru.scene_lines(
            args, Layout.right_edge, variety.place, parked_car, asset, out_dir, reflex, span=fx.span
        )
        vru_meta["spectra"] = vru_spectra
        vru_meta["removed_traffic"] = vru_cleared
        L += vru_lines

    median_x = Layout.median_l + MEDIAN_W / 2 + LEFT_SHOULDER / 2 - 0.6
    L += variety.structures(var, out_dir, Layout, median_x, mesh, box, sign_legend, LANE_W)
    night_lines, night_meta = night.scene_lights(
        args,
        nopts,
        out_dir,
        spd,
        cars_meta,
        eye,
        median_x,
        (0.0, Layout.right_edge),
        (ROAD_Z0 + 8.0, 900.0),
        lamp_heads=var.lamp_heads if var.lamp_posts else None,
        lamp_spacing_m=var.lamp_spacing_m,
        place=variety.place,
    )
    L += night_lines

    rain_meta = None
    if rain.enabled(args):
        fov = args.fov if args.camera != "realistic" else 90.0
        rain_lines, rain_meta = rain.scene_lines(args, out_dir, eye, fov, args.xres / args.yres, rain_notes)
        L += [*rain_lines, ""]
    snow_meta = None
    if snow.enabled(args):
        geo = {
            "paved": [(Layout.median_l, Layout.right_paved), (Layout.opp_paved, Layout.median_l)],
            "lane_centres": [Layout.lane_center(i) for i in (*range(N_LANES), *range(-N_LANES, 0))],
            "banks": [(Layout.right_paved, 1.0), (Layout.opp_paved, -1.0)],
            "lane_lines": [
                inner + side * k * LANE_W for side, inner in ((1, 0.0), (-1, Layout.opp_inner)) for k in (1, 2)
            ],
            "z0": ROAD_Z0,
            "z1": ROAD_Z1,
            "fov_deg": args.fov if args.camera != "realistic" else 90.0,
            "aspect": args.xres / args.yres,
        }
        smats, sgeom, snow_meta = snow.scene_lines(args, wl, spd, out_dir, geo, eye, mesh, quads_mesh, extrude_profile)
        if args.snow != "none":
            kind = "snow" if args.snow_brdf == "art" else "diffuse"
            verge = f'"string type" "{kind}" "spectrum reflectance" "spd/snow_verge.spd"'
            L = snow.replace_materials(L, {g: f'MakeNamedMaterial "{g}" {verge}' for g in ("grass", "grass_far")})
        w = L.index("WorldBegin")
        L[w + 1 : w + 1] = smats
        L += [*sgeom, ""]
        snow_meta["notes"] = snow_notes
        if coat is not None:
            snow_meta["coat"] = coat.meta()
    L += fx.windscreen_lines(out_dir, wl, eye)
    wet_meta = None
    if wet.enabled(args):  # last: also wets the road-wear marking materials emitted with the geometry
        L, wet_meta = wet.apply_materials(L, args, wl, spd, out_dir, wear)
        if spray_meta is not None:
            wet_meta["spray"] = wet.manifest_spray(spray_meta)
    scene_path = out_dir / "highway.pbrt"
    L, coat_meta = coat_cal.calibrate_scene(L, spd, write_spd)
    scene_path.write_text("\n".join(L) + "\n")

    manifest = {
        "scene": scene_path.name,  # relative to this manifest, like film.filename and spd/
        "generator": "tools/build_highway_scene.py",
        "units": "metres; y up; road along +z; +x image-right",
        "film": {
            "type": args.film,
            "filename": film_out,
            "xresolution": args.xres,
            "yresolution": args.yres,
            **(
                {
                    "nbuckets": args.spectral_nbuckets,
                    "lambdamin": film_band(args)[0],
                    "lambdamax": film_band(args)[1],
                    "spectra_lambda_range_nm": [args.spectral_lambda_min, args.spectral_lambda_max],
                }
                if args.film == "spectral"
                else {}
            ),
        },
        "camera": {
            "type": camera_kind,
            "height_m": args.cam_height,
            "lane": args.cam_lane,
            "pitch_deg": args.cam_pitch,
            "lookat": {"eye": eye.tolist(), "target": target.tolist(), "up": [0.0, 1.0, 0.0]},
            "fov_deg": None if camera_kind == "realistic" else float(args.fov),
            **(
                {
                    "lensfile": args.lensfile,
                    "aperture_diameter_mm": args.aperture_diameter_mm,
                    "film_diagonal_mm": args.film_diagonal_mm,
                    "focus_distance": args.focus_distance,
                }
                if camera_kind == "realistic"
                else {}
            ),
            **(
                {"lens_radius": args.thinlens_lens_radius, "focal_distance": args.focus_distance}
                if camera_kind == "thinlens"
                else {}
            ),
        },
        "lighting": {
            "sun": {
                "elevation_deg": elev,
                "azimuth_deg": args.sun_azimuth,
                "direction_world": sun_w.tolist(),
                "illuminance_normal_lux": e_dn,
                "illuminance_horizontal_lux": e_dn * sin_el,
                "spectrum": "spd/sun.spd",
            },
            "sky": {
                "source": args.sky,
                "description": sky_desc,
                "illuminance_horizontal_lux": e_sky_h,
                "rotate_y_deg": sky_rot,
                **({"spectral": sky_light["manifest"]} if sky_light else {}),
            },
            "reference_illuminance_lux": e_ref,
            "reference_illuminance_exr_lux": 683.0 * PBRT_CIE_Y_INTEGRAL * e_ref,
            "reference": "horizontal illuminance (sun + sky) at road level, unoccluded",
            "model": "clear-sky direct-normal 128 klux*exp(-0.21 m_KY); sky from HDRI ratio or IESNA fit",
        },
        "road": {
            "lanes_per_direction": N_LANES,
            "lane_width_m": LANE_W,
            "markings": "MUTCD: yellow left edge, broken white 3.05/9.14 m, solid white right edge",
            "surface": args.road,
            "surface_spd": ROAD_SURFACES.get(args.road, "asphalt_aged"),
            "verge": args.verge,
            "detile": None if road_tex is None or wear is not None else args.road_detile,
            "length_m": ROAD_Z1 - ROAD_Z0,
            "wear": wear.summary if wear is not None else None,
            **({"rtable": rtable.summary()} if rtable is not None else {}),
            "coat_calibration": coat_meta,
            **({"wet": wet_meta} if wet_meta else {}),
        },
        "cars": cars_meta,
        "vegetation": veg_meta,
        "atmosphere": atm["manifest"] if atm else None,
        **({"rain": rain_meta} if rain_meta else {}),
        **({"snow": snow_meta} if snow_meta else {}),
        "distant_terrain": "hills (tools/highway_backdrop.py)" if backdrop.enabled(args) else None,
        "variety": var.manifest(),
        **({"swir": swir.manifest(args)} if swir.enabled(args) else {}),
        "assets": used_assets,
        "missing_assets_fallback": fallbacks,
        "approximations": [
            "Road-marking glass-bead retroreflection is not modelled (pbrt has no retroreflective BSDF); "
            "markings and sign sheeting use their daytime diffuse/sheen appearance.",
            sky_light["approximation"]
            if sky_light
            else "Sky radiance is RGB (HDRI or analytic) upsampled by pbrt; the sun is spectral.",
            "Asphalt/grass colour maps modulate the analytic spectral reflectance by luminance only.",
            "No atmospheric scattering medium (aerial perspective comes only from the sky map)."
            if atm is None
            else "Atmosphere: horizontally uniform grid medium, single HG phase (Rayleigh folded into g); "
            "lights are at the top of the layer, road illuminance from a plane-parallel MC model.",
            *([swir.approximation()] if swir.enabled(args) else []),
            *(
                [
                    f"Biased: point lamps are evaluated against glossy lobes roughened to GGX alpha {lamp_regularize:g} "
                    "after the first non-specular bounce (--lamp-regularize, pbrt patch 0036); 0 turns it off."
                ]
                if lamp_regularize > 0
                else []
            ),
        ],
    }
    night.update_manifest(manifest, nopts, night_lighting, night_meta)
    manifest.update(fx.manifest())
    manifest.update(mats.manifest())
    if sign_meta:
        sign_meta["replaced"] = ["procedural speed_sign plate at 60 m"]
        manifest["signs"] = sign_meta
    if vru_meta is not None:
        manifest["vru"] = vru_meta
    if args.light_layers:
        layers = light_layers.split(scene_path, light_layers.HIGHWAY_LAYERS)
        for entry in layers:
            entry["output"] = light_layers.layer_output(film_out, entry["name"])
        manifest["light_layers"] = {"pixelsamples": args.pixelsamples, "layers": layers}
    (out_dir / "highway_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"wrote {_rel(repo, scene_path)} (+ highway_manifest.json); horizontal illuminance "
        f"{manifest['lighting']['reference_illuminance_lux']:.4g} lux"
    )
    if fallbacks:
        print(f"warning: missing assets replaced by fallbacks: {fallbacks}", file=sys.stderr)


if __name__ == "__main__":
    main()
