#!/usr/bin/env bash
# Stopped-down (f/5.6) test of the through-focus study (docs/THROUGH_FOCUS.md).
# At f/2.8 wide_22mm.dat's zonal spherical aberration puts best focus ~100 um in front of the
# paraxial focus (dz = 0), outside the +-50 um sweep. At f/5.6 a real-ray trace puts G best focus
# near dz = -50 um, so this renders a coarse through-focus set (-100..+50 um, 25 um steps;
# seed 0, 256 spp) to check where the rendered peak lands and that scoring holds at every step.
# Everything goes to out/through_focus/f56_test/ (log: run.log).
#
#   bash scripts/through_focus_stopdown_test.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=venv/bin/python
S=out/through_focus/f56_test
DZ=(-100 -75 -50 -25 0 25 50)
mkdir -p "$S"
exec > >(tee "$S/run.log") 2>&1
echo "== start $(date -Is) on $(hostname), $(nproc) cores"

$PY tools/through_focus.py plan --study-dir "$S" --recipe-a study_tf_wide22_f56_A --recipe-b study_tf_wide22_f56_B
# quick-test overrides: dz grid -100..+60 in 5 um steps (only DZ is rendered), one seed, 256 spp, 4 noise trials
$PY - "$S/study.json" <<'EOF'
import json, sys
p = sys.argv[1]; c = json.load(open(p))
c["dz_um"] = {"start": -100.0, "stop": 60.0, "step": 5.0}
c["seeds"] = [0]; c["spp"] = 256; c["noise"]["trials"] = 4
json.dump(c, open(p, "w"), indent=2)
print("overrides: dz -100..+60 step 5, seeds [0], spp 256, noise trials 4")
EOF
$PY tools/through_focus.py plan --study-dir "$S"  # re-plan the steps on the new dz grid

t0=$(date +%s)
$PY tools/through_focus.py locate --study-dir "$S"
t1=$(date +%s); echo "== locate: $((t1 - t0)) s"
$PY tools/through_focus.py render --study-dir "$S" --only-dz "${DZ[@]}"
t2=$(date +%s); echo "== render ${#DZ[@]} dz x 3 crops: $((t2 - t1)) s"
$PY tools/through_focus.py process --study-dir "$S"
t3=$(date +%s); echo "== process: $((t3 - t2)) s"
$PY tools/through_focus.py score --study-dir "$S"
t4=$(date +%s); echo "== score: $((t4 - t3)) s"

$PY - "$S" <<'EOF'
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = Path(sys.argv[1])
cfg = json.load(open(S / "study.json"))
rois = json.load(open(S / "scores" / "rois.json"))
tag = min(cfg["steps"], key=lambda s: abs(s["dz_um"]))["tag"]

# crop previews at dz = 0 with edge ROIs, both arms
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
        ax.set_title(f"arm {arm} · {p['id']} · field {p['field_measured']:.3f} · dz 0", fontsize=9)
        ax.axis("off")
fig.tight_layout()
fig.savefig(S / "crops_dz0.png", dpi=110)

# MTF at 83 lp/mm vs dz, clean pre-CFA, mean over the two edges of each kind
rows = [r for r in csv.DictReader(open(S / "scores" / "sfr.csv")) if r["pass"] == "clean" and r["sampling"] == "full"]
acc = defaultdict(list)
for r in rows:
    acc[(r["patch"], r["kind"], r["channel"], r["arm"], float(r["dz_um"]))].append(float(r["mtf_83lpmm"]))
dzs = sorted({k[4] for k in acc})
curves = sorted({k[:4] for k in acc})
print("\nMTF @ 83.3 lp/mm vs dz (um), clean, full sampling, mean of 2 edges")
print(f"{'patch':9s} {'kind':11s} ch arm | " + " ".join(f"{d:+6.0f}" for d in dzs) + " | peak dz")
for c in curves:
    v = [np.mean(acc[c + (d,)]) if acc.get(c + (d,)) else np.nan for d in dzs]
    pk = dzs[int(np.nanargmax(v))] if np.isfinite(v).any() else np.nan
    print(f"{c[0]:9s} {c[1]:11s} {c[2]:2s} {c[3]:3s} | " + " ".join(f"{x:6.3f}" for x in v) + f" | {pk:+.0f}")

fig, axes = plt.subplots(1, len(cfg["patches"]), figsize=(5 * len(cfg["patches"]), 4), squeeze=False)
col = {"R": "#d62728", "G": "#2ca02c", "B": "#1f77b4"}
for j, p in enumerate(cfg["patches"]):
    ax = axes[0, j]
    for c in curves:
        if c[0] != p["id"]:
            continue
        v = [np.mean(acc[c + (d,)]) if acc.get(c + (d,)) else np.nan for d in dzs]
        ls = "-" if c[3] == "A" else "--"
        mk = "o" if c[1] in ("tangential", "v") else "s"
        ax.plot(dzs, v, ls, marker=mk, ms=3, color=col[c[2]], lw=1, label=f"{c[1][:3]} {c[2]} {c[3]}")
    ax.set_title(f"{p['id']} (field {p['field_measured']:.2f})", fontsize=9)
    ax.set_xlabel("dz (um)"); ax.set_ylabel("MTF @ 83.3 lp/mm"); ax.set_ylim(0, 1); ax.grid(alpha=0.3)
axes[0, 0].legend(fontsize=6, ncol=2)
fig.tight_layout()
fig.savefig(S / "mtf83_vs_dz.png", dpi=110)
EOF
echo "== done $(date -Is); total $(( $(date +%s) - t0 )) s"
