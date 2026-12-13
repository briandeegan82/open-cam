# Through-focus A/B study

`tools/through_focus.py` sweeps the sensor plane through focus, measures slanted-edge MTF at
several field points and compares two camera recipes that share the same pbrt optics. The first
study is a **fidelity check**: how much does the traced-pupil diffraction term change the
through-focus behaviour that pbrt's geometric ray tracing predicts?

| arm | recipe | lens model | optics |
|---|---|---|---|
| A | `study_tf_wide22_f28_A` | `study_tf_wide22_f28_diffraction` | pbrt geometric (defocus, aberrations, dispersion) x traced-pupil diffraction (`diffraction_only`) |
| B | `study_tf_wide22_f28_B` | `study_tf_wide22_f28_geometric` | pbrt geometric only |

Both use `wide_22mm.dat` at a stop of 8.708 mm (traced f/2.80), dispersion split on, and the
sensor `study_tf_3um`: 3.0 um RGGB, no OLPF, no crosstalk, no PRNU/DSNU, fill factor 1.0, no
analytic shading (pbrt traces vignetting). `post_psf` does not change the pbrt render, so **both
arms are scored from the same renders**: A - B isolates the diffraction term with identical
Monte Carlo noise.

## Scene

`tools/build_through_focus_chart.py`: a flat chart at 4.0 m, square to the camera, with a bright
slanted square (4:1 contrast, flat greys) at 0, 0.5 and 0.8 of the image half-diagonal on the
horizontal axis. Each square is rotated 5 deg, so per patch two near-vertical edges give the
**tangential** (meridional) MTF and two near-horizontal edges the **sagittal** MTF (centre patch:
`v` / `h`). The horizontal axis is not a convenience: at any other azimuth the radial/tangential
edges are inclined to the pixel grid and ISO 12233 SFR cannot score them without resampling.

Film: pbrt's realistic-camera default 35 mm diagonal at 9708 x 6472 = 2.9998 um pixels. Only
crop windows around the patches are rendered.

## Focus sweep

pbrt focuses by moving the whole lens relative to the film. With the chart fixed at 4.0 m, a lens
focus distance `s_f` displaces the film from the chart's image by `dz = t(s_f) - t(4 m)` (`t`:
pbrt's film-to-rear-element distance; `dz > 0` = sensor further from the lens). `plan`
reproduces pbrt's `FocusThickLens` from a paraxial trace of the lens file and inverts it: dz from
-50 to +50 um in 5 um steps maps to focus distances 6.70 m ... 2.86 m. That covers about 3x the
depth of focus (2Nc = +-17 um for c = 2 px). pbrt focuses at the file's n_d, so measured best focus
per channel shows the longitudinal colour; spherical aberration moves it off dz = 0 as well. Both
are results, not errors.

## Protocol

```
S=out/through_focus/fidelity_v1
venv/bin/python tools/through_focus.py plan    --study-dir $S   # dz grid -> focus distances
venv/bin/python tools/through_focus.py locate  --study-dir $S   # 1213x809, 16 spp full frame -> crop windows
venv/bin/python tools/through_focus.py render  --study-dir $S   # 21 dz x 3 patches x 2 seeds, 1024 spp
venv/bin/python tools/through_focus.py process --study-dir $S   # arm A: lens_diffraction; both: QE -> electrons
venv/bin/python tools/through_focus.py score   --study-dir $S   # SFR per edge / channel / sampling
venv/bin/python tools/through_focus.py report  --study-dir $S   # summary.md, CSVs, figures
```

`all` runs every stage; `--dry-run` prints the pbrt / tool commands; finished files are skipped
unless `--force`. Settings live in `$S/study.json` (written by `plan`; edit it, then re-run later
stages): `dz_um`, `spp`, `seeds`, `pbrt_args` (e.g. `["--gpu"]`), `crop_margin_px`, `roi`,
`noise`, `metric`.

1. **Locate.** One low-resolution full frame finds where each patch actually lands (distortion
   moves them off their paraxial positions) and gives full-resolution crop windows: patch +
   `crop_margin_px` (96), origins on multiples of 4 so the RGGB phase is the same in every crop.
   The measured field position, not the nominal one, is used everywhere after this.
2. **Render.** Per dz the chart is regenerated with that focus distance and each patch is rendered
   with `pbrt --cropwindow`, two seeds (seed spread = Monte Carlo error bars).
3. **Process.** Arm A gets the traced-pupil diffraction PSF at that step's focus distance
   (`tools/lens_diffraction_psf.py`, 3.0 um, 9 x 7 tiles); arm B none. Both go through the repo's
   radiometric chain (QE x IRCF per R/G/B) on the full 3.0 um grid.
4. **Score.** Edge ROIs (80 px across the edge x 60 % of the edge length) are fixed once, from arm
   B at dz = 0, and reused for every step and both arms. Exposure is fixed once (centre patch at 70 %
   of full well) and reused, so defocus changes contrast only.
   * clean pass: SFR per channel on the pre-CFA 3.0 um planes (`full`: R, G, B -- the optics) and
     on the RGGB planes (`cfa`: R, Gr, Gb, B at 6.0 um -- what the sensor samples);
   * noisy pass: 8 trials of shot noise + read noise + 12-bit quantisation + full-well clip with the
     recipe's EMVA values, scored on the RGGB planes.
   Metrics: MTF50, MTF10, MTF at 41.7 / 83.3 / 166.7 lp/mm (Nyquist/4, /2, Nyquist of 3.0 um).
5. **Report** (default metric MTF at 83.3 lp/mm): per curve, best focus (quadratic fit to the 5
   points around the peak), peak MTF, DOF50 (full width above half the peak) and the width above a
   fixed 0.3; per A/B pair, peak ratio, best-focus shift, DOF ratio and the defocus beyond which
   |A - B| stays below 5 % of B's peak on each side.

## What to look for

* **Peak.** At f/2.8, 550 nm the diffraction MTF at 83 lp/mm is about 0.84 (0.68 at Nyquist, 167 lp/mm), so A
  should peak clearly below B, with the gap larger in R than in B (diffraction scales with
  wavelength).
* **Convergence.** Away from focus geometric blur dominates and the arms meet; where they meet is
  the defocus range over which a geometric-only model is adequate.
* **Best focus.** Diffraction is applied as a convolution with a focus-independent kernel, so it
  should not move best focus; a shift beyond the seed spread is a red flag.
* **Field.** Tangential vs sagittal best focus at 0.5 and 0.8 field = astigmatism; their mean vs
  the centre = field curvature.

## Known limits

* `diffraction_only` multiplies MTFs (geometric x aberration-free diffraction). It is exact when
  the wavefront error is well below or well above a wavelength and approximate in between, i.e. a
  few um either side of focus at f/2.8 (Hopkins 1955; `docs/LENS_MODELS.txt`). Part of the A/B gap
  near focus is this approximation, not physics. A wave-optics reference (`combine: wave_optics`
  on a pinhole render at one object distance) would bound it.
* Field 0.8 on the horizontal axis of a 3:2 film is ~75 px from the frame edge at 3.0 um; `locate`
  warns when a crop window is clipped. Edge ROIs that would leave the crop stop `score` with a
  message (raise `crop_margin_px` or lower the field).
* The noise model in `score` covers only the terms `study_tf_3um` leaves enabled (shot, read,
  quantisation, clipping). A recipe with PRNU, FPN, defects or crosstalk on needs
  `apply_emva_noise` instead.
* Dead leaves (texture MTF) is planned as a second patch type at the same field points; it will
  reuse the same renders.
