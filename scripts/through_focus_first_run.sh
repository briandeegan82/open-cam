#!/usr/bin/env bash
# First test run of the through-focus fidelity study (docs/THROUGH_FOCUS.md):
# plan -> locate -> render dz = 0 only (seed 0, 256 spp) -> process -> score, plus crop previews.
# Checks that the pbrt crop windows, lens_diffraction on cropped EXRs and the electron chain work
# before the full 126-render sweep. Everything goes to out/through_focus/first_run/ (log: run.log).
#
#   bash scripts/through_focus_first_run.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=venv/bin/python
S=out/through_focus/first_run
mkdir -p "$S"
exec > >(tee "$S/run.log") 2>&1
echo "== start $(date -Is) on $(hostname), $(nproc) cores"

$PY tools/through_focus.py plan --study-dir "$S"
# quick-test overrides: one seed, 256 spp, 4 noise trials
$PY - "$S/study.json" <<'EOF'
import json, sys
p = sys.argv[1]; c = json.load(open(p))
c["seeds"] = [0]; c["spp"] = 256; c["noise"]["trials"] = 4
json.dump(c, open(p, "w"), indent=2)
print("overrides: seeds [0], spp 256, noise trials 4")
EOF

t0=$(date +%s)
$PY tools/through_focus.py locate --study-dir "$S"
t1=$(date +%s); echo "== locate: $((t1 - t0)) s"
$PY tools/through_focus.py render --study-dir "$S" --only-dz 0
t2=$(date +%s); echo "== render dz=0 (3 crops): $((t2 - t1)) s"
$PY tools/through_focus.py process --study-dir "$S"
t3=$(date +%s); echo "== process: $((t3 - t2)) s"
$PY tools/through_focus.py score --study-dir "$S"
t4=$(date +%s); echo "== score: $((t4 - t3)) s"

$PY - "$S" <<'EOF'
import csv, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = Path(sys.argv[1])
cfg = json.load(open(S / "study.json"))
rois = json.load(open(S / "scores" / "rois.json"))
tag = min(cfg["steps"], key=lambda s: abs(s["dz_um"]))["tag"]

# crop previews with edge ROIs, both arms
fig, axes = plt.subplots(2, len(cfg["patches"]), figsize=(4 * len(cfg["patches"]), 8), squeeze=False)
for j, p in enumerate(cfg["patches"]):
    for i, arm in enumerate(("A", "B")):
        e = np.load(S / "electrons" / arm / tag / f"{p['id']}_s0.npz")["e_rgb"]
        ax = axes[i, j]
        ax.imshow(e[..., 1], cmap="gray")
        for r in rois["rois"][p["id"]]:
            x0, y0, x1, y1 = r["roi"]
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, color="#f47230", lw=1))
            ax.text(x0, y0 - 3, r["kind"][:3], color="#f47230", fontsize=7)
        ax.set_title(f"arm {arm} · {p['id']} · field {p['field_measured']:.3f}", fontsize=9)
        ax.axis("off")
        print(f"{arm} {p['id']}: crop {e.shape}, G electrons min/median/max "
              f"{e[...,1].min():.4g} / {np.median(e[...,1]):.4g} / {e[...,1].max():.4g}, finite {np.isfinite(e).all()}")
fig.tight_layout()
fig.savefig(S / "crops_dz0.png", dpi=110)

# MTF table at dz = 0, clean pre-CFA, mean over the two edges of each kind
rows = [r for r in csv.DictReader(open(S / "scores" / "sfr.csv")) if r["pass"] == "clean" and r["sampling"] == "full"]
acc = {}
for r in rows:
    acc.setdefault((r["patch"], r["kind"], r["channel"], r["arm"]), []).append(r)
print("\npatch     kind        ch | MTF50 lp/mm A / B  | MTF@83 A / B   (A/B)| MTF@167 A / B  | edge angle")
for key in sorted({k[:3] for k in acc}):
    a, b = acc.get(key + ("A",), []), acc.get(key + ("B",), [])
    if not a or not b:
        continue
    m = lambda rs, c: np.mean([float(x[c]) for x in rs])
    print(f"{key[0]:9s} {key[1]:11s} {key[2]:2s} | {m(a,'mtf50_lpmm'):6.1f} / {m(b,'mtf50_lpmm'):6.1f} | "
          f"{m(a,'mtf_83lpmm'):.3f} / {m(b,'mtf_83lpmm'):.3f} ({m(a,'mtf_83lpmm')/m(b,'mtf_83lpmm'):.2f}) | "
          f"{m(a,'mtf_167lpmm'):.3f} / {m(b,'mtf_167lpmm'):.3f} | {m(b,'edge_angle_deg'):+.2f}")
EOF
echo "== done $(date -Is); total $(( $(date +%s) - t0 )) s"
