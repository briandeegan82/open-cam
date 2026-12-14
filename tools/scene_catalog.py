#!/usr/bin/env python3
"""Validate and expand a scene catalog YAML into builder commands.

A catalog groups scenes by family (highway, urban, rural, garage, tunnel).
Each entry lists a builder script and its arguments. Unknown fields, bad
values and unknown families are rejected with the scene name, field and
value so mistakes are found before any render starts.

Entries may also declare ``traffic`` and ``focus-distances`` lists. The
catalog tool performs a cross-product of all such lists per entry to
produce one output scene per combination.

Usage

    venv/bin/python tools/scene_catalog.py config/catalog/highway_demo.yaml

Verified requirements

- E01-REQ-01 valid catalog prints one command per scene
- E01-REQ-02 unknown field fails naming scene + field
- E01-REQ-03 bad value fails naming scene + field + value
- E01-REQ-04 multi-value entries expand via cross-product
- E01-REQ-05 duplicate expanded names are rejected
- E01-REQ-06 focus-distance with pinhole/perspective is rejected
- E01-REQ-09 per-family flag validation: only allowed flags per family
- E01-REQ-11 schema document matches code
- E01-REQ-10 unknown family is rejected
"""

from __future__ import annotations

import sys
from itertools import product
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator

# Known scene families → their builder module
FAMILY_BUILDERS: dict[str, str] = {
    "highway": "tools/build_highway_scene.py",
    "urban": "tools/build_urban_scene.py",
    "rural": "tools/build_rural_scene.py",
    "garage": "tools/build_garage_scene.py",
    "tunnel": "tools/build_tunnel_scene.py",
}

# Expanded multi-value keys (these do NOT become args; they drive expansion)
EXPANSION_KEYS = {"traffic", "focus-distances"}
# Per-entry allowed keys
ENTRY_ALLOWED_KEYS = {"family", "args", "traffic", "focus-distances"}

# Per-family forbidden flags: fast-path validation against flags that are
# never valid for a given family (e.g. --snow is outdoor-only; garage is indoor).
# Keys are bare flag names (without the leading '--').
# If a flag appears in the entry's args and is in this family's set, it is rejected.
FAMILY_FORBIDDEN_FLAGS: dict[str, set[str]] = {
    "garage": {
        "snow",
        "snow-grain-mm",
        "snow-dirt",
        "snow-coat",
        "snowfall-mmh",
        "snowfall-range-m",
        "snowflake-density",
        "road",
        "road-wear",
        "road-wear-texel-m",
        "road-rtable",
        "road-detile",
        "verge",
        "deer",
        "deer-distance-m",
        "deer-offset-m",
        "deer-heading-deg",
        "ego-beam",
        "oncoming",
        "oncoming-beam",
        "oncoming-distance-m",
    },
    "tunnel": {
        "snow",
        "snow-grain-mm",
        "snow-dirt",
        "snow-coat",
        "snowfall-mmh",
        "snowfall-range-m",
        "snowflake-density",
        "verge",
        "deer",
        "deer-distance-m",
        "deer-offset-m",
        "deer-heading-deg",
        "ego-beam",
        "oncoming",
        "oncoming-beam",
        "oncoming-distance-m",
        "traffic",
        "proxy-cars",
        "seed",
        "allow-missing-assets",
        "road",
        "road-wear",
        "road-wear-texel-m",
        "road-rtable",
        "road-detile",
        "haze",
        "visibility-m",
        "global-illuminance-lux",
        "sun-elevation",
        "sun-azimuth",
        "sky",
        "sky-spectrum",
    },
}


class CatalogEntry(BaseModel):
    """One scene entry in a catalog."""

    family: str = Field(..., description="Scene family: highway, urban, rural, garage or tunnel.")
    args: list[str] = Field(default_factory=list, description="Builder CLI arguments for this scene.")
    traffic: list[str] = Field(default_factory=list, description="Traffic variants to expand over.")
    focus_distances: list[float | int] = Field(
        default_factory=list,
        description="Focus-distance variants (metres) to expand over.",
    )

    @field_validator("family")
    @classmethod
    def _valid_family(cls, v: str) -> str:
        if v not in FAMILY_BUILDERS:
            raise ValueError(f"unknown family '{v}': must be highway, urban, rural, garage or tunnel")
        return v


class Catalog(BaseModel):
    """Top-level catalog document."""

    schema_version: int = Field(default=1, description="Catalog file schema version (currently 1).")
    scenes: dict[str, CatalogEntry] = Field(default_factory=dict, description="Scene name → entry mapping.")

    @field_validator("schema_version")
    @classmethod
    def _version(cls, v: int) -> int:
        if v != 1:
            raise ValueError("only schema version 1 is supported")
        return v


KNOWN_TOP_KEY = "scenes"


def validate_catalog(path: Path) -> tuple[dict, list[str]]:
    """Parse and validate a catalog YAML.

    Returns (parsed_catalog_dict, list_of_error_strings).
    Error strings are printed on failure.
    """
    try:
        data = yaml.safe_load(path.read_text()) or {}
    except yaml.YAMLError as exc:
        return {}, [f"error: parse failed: {exc}"]

    errors: list[str] = []

    # Validate schema_version
    sv = data.get("schema_version")
    if sv is not None:
        try:
            sv_int = int(sv)
        except (TypeError, ValueError):
            errors.append(f"error: 'schema_version' is not a valid integer: {sv!r}")
        else:
            if sv_int != 1:
                errors.append(f"error: 'schema_version' {sv_int}: only version 1 is supported")

    # Check for unknown top-level keys (anything besides 'scenes' or 'schema_version')
    for key in data:
        if key not in (KNOWN_TOP_KEY, "schema_version"):
            errors.append(f"error: unknown top-level field: '{key}'")

    # Validate per-scene entries
    scenes = data.get(KNOWN_TOP_KEY, {})
    if not isinstance(scenes, dict):
        return {}, ["error: 'scenes' must be a mapping"]

    for scene_name, entry_raw in scenes.items():
        if not isinstance(entry_raw, dict):
            errors.append(f"error: scene '{scene_name}': value must be a mapping")
            continue
        entry_keys = set(entry_raw.keys())
        # Flags are not a per-entry field; they belong inside 'args'
        unknown_keys = entry_keys - ENTRY_ALLOWED_KEYS
        for k in sorted(unknown_keys):
            val = entry_raw[k]
            val_repr = str(val)
            if isinstance(val, (dict, list)):
                val_repr = repr(val)
            errors.append(f"error: scene '{scene_name}': unknown field '{k}' (value: {val_repr})")
        for k in ("family",):
            if k not in entry_raw:
                errors.append(f"error: scene '{scene_name}': missing required field '{k}'")

        # family value validation
        family_val = entry_raw.get("family")
        if isinstance(family_val, str) and family_val not in FAMILY_BUILDERS:
            errors.append(
                f"error: scene '{scene_name}': family '{family_val}' out of {{highway, urban, rural, garage, tunnel}}"
            )

        # traffic list validation
        traffic_val = entry_raw.get("traffic", [])
        if isinstance(traffic_val, list):
            for tv in traffic_val:
                if isinstance(tv, str) and tv not in ("default", "none"):
                    errors.append(f"error: scene '{scene_name}': traffic value '{tv}' invalid")
        elif traffic_val is not None:
            errors.append(f"error: scene '{scene_name}': 'traffic' must be a list")

        # focus-distances list validation
        fd_val = entry_raw.get("focus-distances", [])
        if isinstance(fd_val, list):
            for fv in fd_val:
                try:
                    float(fv)
                except (TypeError, ValueError):
                    errors.append(f"error: scene '{scene_name}': focus-distance value {fv!r} is not a number")
        elif fd_val is not None:
            errors.append(f"error: scene '{scene_name}': 'focus-distances' must be a list")

        # E01-REQ-06: focus-distance with pinhole / perspective
        if fd_val and fd_val:
            cam = None
            # walk args looking for --camera
            raw_args = entry_raw.get("args", [])
            for i, a in enumerate(raw_args):
                if a == "--camera" and i + 1 < len(raw_args):
                    cam = raw_args[i + 1]
                    break
                # --camera=<value> form
                if a.startswith("--camera="):
                    cam = a.split("=", 1)[1]
            if cam and cam in ("pinhole", "perspective"):
                errors.append(
                    f"error: scene '{scene_name}': camera '{cam}' does not support focus-distance; "
                    "use 'realistic' or 'thinlens'"
                )

        # E01-REQ-09: per-family forbidden flag check
        family_field = entry_raw.get("family", "")
        if isinstance(family_field, str) and family_field in FAMILY_FORBIDDEN_FLAGS:
            forbidden = FAMILY_FORBIDDEN_FLAGS[family_field]
            for arg in entry_raw.get("args", []):
                if arg.startswith("--"):
                    flag_name = arg.lstrip("-")
                    if flag_name in forbidden:
                        errors.append(
                            f"error: scene '{scene_name}': flag --{flag_name} is not valid for family '{family_field}'"
                        )

    return data, errors


def _expand_entry(scene_name: str, entry_raw: dict) -> list[tuple[str, list[str]]]:
    """Expand one catalog entry: return list of (expanded_name, args_list).

    If no expansion keys are set (traffic or focus-distances), returns a
    single entry with the original args.
    """
    base_args = list(entry_raw.get("args", []))
    traffic_vals = entry_raw.get("traffic", [])
    fd_vals = entry_raw.get("focus-distances", [])

    if not traffic_vals and not fd_vals:
        return [(scene_name, base_args)]

    traffic_vals = traffic_vals or ["default"]
    fd_vals = [float(fv) for fv in (fd_vals or [5])]

    results: list[tuple[str, list[str]]] = []
    for tv, fvd in product(traffic_vals, fd_vals):
        suffix_parts = []
        if len(traffic_vals) > 1:
            suffix_parts.append(f"traffic-{tv}")
        if len(fd_vals) > 1:
            suffix_parts.append(f"focus-{int(fvd) if fvd == int(fvd) else fvd}")
        expanded_name = f"{scene_name}_{'_'.join(suffix_parts)}"
        extra = [
            "--camera",
            "realistic",
            "--focus-distance",
            str(fvd),
            "--traffic",
            tv,
        ]
        results.append((expanded_name, base_args + extra))
    return results


def expand_catalog(data: dict) -> tuple[list[str], list[str]]:
    """Expand a validated catalog into builder command lines.

    Returns (commands, duplicates).  Non-empty duplicates means name collisions.
    """
    scenes = data.get(KNOWN_TOP_KEY, {})
    if not isinstance(scenes, dict):
        return [], ["error: 'scenes' must be a mapping"]

    commands: list[str] = []
    all_names: list[str] = []

    for scene_name, entry_raw in scenes.items():
        if not isinstance(entry_raw, dict):
            continue
        family = entry_raw.get("family", "highway")
        builder = FAMILY_BUILDERS[family]
        expanded = _expand_entry(scene_name, entry_raw)
        for exp_name, exp_args in expanded:
            all_names.append(exp_name)
            args_str = " ".join(exp_args)
            commands.append(f"python {builder} --name {exp_name} {args_str}".strip())

    seen_names: list[str] = []
    duplicates: list[str] = []
    for n in all_names:
        if n in seen_names and n not in duplicates:
            duplicates.append(n)
        seen_names.append(n)

    return commands, duplicates


def expand_scenes(data: dict) -> list[tuple[str, str, list[str]]]:
    """Expand a validated catalog into (expanded_name, family, builder_args) triples.

    Same expansion as ``expand_catalog`` (name suffixing plus focus-distance args) but
    returns structured per-scene data instead of display command strings; catalog
    drivers build their builder argv from this, never from the rendered strings.
    """
    scenes = data.get(KNOWN_TOP_KEY, {})
    if not isinstance(scenes, dict):
        return []
    out: list[tuple[str, str, list[str]]] = []
    for scene_name, entry_raw in scenes.items():
        if not isinstance(entry_raw, dict):
            continue
        family = entry_raw.get("family", "highway")  # same default as expand_catalog
        for exp_name, exp_args in _expand_entry(scene_name, entry_raw):
            out.append((exp_name, family, exp_args))
    return out


def duplicate_expanded_names(data: dict) -> list[str]:
    """Return the duplicated expanded scene names, in order of first repetition.

    Two entries (or two expansions of one entry) clash when they produce the same
    expanded name; a driver aborts before building anything when this is non-empty.
    """
    seen: set[str] = set()
    duplicates: list[str] = []
    for name, _family, _args in expand_scenes(data):
        if name in seen and name not in duplicates:
            duplicates.append(name)
        seen.add(name)
    return duplicates


def main(argv: list[str] | None = None) -> None:
    if not argv:
        argv = sys.argv[1:]

    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        sys.exit(0)

    catalog_path = Path(argv[0])
    if not catalog_path.is_file():
        print(f"error: catalog file not found: {catalog_path}", file=sys.stderr)
        sys.exit(2)

    data, errors = validate_catalog(catalog_path)
    if errors:
        for err in errors:
            print(err, file=sys.stderr)
        sys.exit(1)

    commands, duplicates = expand_catalog(data)
    if duplicates:
        for d in duplicates:
            print(f"error: duplicate expanded scene name: '{d}'", file=sys.stderr)
        sys.exit(1)

    for cmd in commands:
        print(cmd)


if __name__ == "__main__":
    main()
