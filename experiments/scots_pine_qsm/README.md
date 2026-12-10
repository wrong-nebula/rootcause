# Scots pine branch traits against laser-scanned pines

Does `tree("scots_pine", ...)` grow branches like real Scots pines? This experiment compares
Rootcause skeletons with TreeQSM cylinder models
([Raumonen et al. 2013](https://doi.org/10.3390/rs5020491)) of terrestrially laser-scanned
*Pinus sylvestris*. It fits a measured growth habit on part of the real trees and tests it with
Kolmogorov–Smirnov on trees the fit never saw.

## Data

| Set | Trees | Source | Used for |
|---|---:|---|---|
| Belgium, plots PSYLA and PSYLB | 30 | [Demol et al., Zenodo 4557401](https://zenodo.org/records/4557401) (TreeQSM 2.3, optimal model per tree, harvest-validated) | fit (20) and held-out test (10) |
| Loobos, the Netherlands | 9 | [Bekkers & Lau, 4TU](https://doi.org/10.4121/2b7e832f-12e9-4d0e-92e2-5aef9bcf9142) (TreeQSM 2.x) | held-out second site, radius-free traits only |

Both datasets are CC BY 4.0. `./fetch_data.sh` downloads only the cylinder models (~16 MB) into
`data/` (git-ignored), not the point clouds.

Data caveats found before fitting:

- **Loobos radii are clamped.** 371 of 454 branch cylinders in `TREE04` have r = 2.5 cm exactly,
  a TreeQSM minimum-radius setting. Branch diameter, branch count and fork ratios from Loobos are
  not usable; only `rel_len`, `rel_height` and `angle_deg` are tested there.
- **QSM fork radii overestimate thin branches.** The sum of child cross-sections over the parent's
  is 1.6–1.8 at the median for forks with parent diameter ≥ 2 cm, and the pooled Leonardo exponent
  runs to the search bound. Only for parent diameter ≥ 20 cm does it settle (Δ ≈ 2.6–2.7), close
  to [Eloy 2011](https://doi.org/10.1103/PhysRevLett.107.258101)'s 1.93–2.21. Fork traits use
  parent diameter ≥ 10 cm.
- **Pooled-branch KS rejects real against real.** Loobos against Belgium, branches pooled, rejects
  on every trait (p from 1e-139 to 0.004). Branches of one tree are not independent, so this
  protocol permutes whole trees instead.

## Skeleton export

The `.glb` does not keep radii: its joint nodes carry only translations. No new export was needed,
because `inspect(name, "branches")` (MCP, or `Session::inspect`) already returns every segment with
`parent`, `order`, `start`, `end`, `r_base` and `r_tip`. `grow.py` reads that, and `qsm.py`
resamples the segments into 25 cm cylinders in TreeQSM's layout, so both sides are measured by
the same code. Root buttresses are dropped.

## Protocol (fixed before fitting)

- **Traits.** First-order branches with base diameter ≥ 2 cm:
  `rel_diam` (base diameter / DBH), `rel_len` (axis length / tree height),
  `rel_height` (insertion height / tree height), `angle_deg` (angle to the parent cylinder).
  Per tree: `slenderness` (height / DBH) and `n_branches`. Per fork with parent diameter ≥ 10 cm:
  `area_ratio` (Σ r_child² / r_parent², 1 under Leonardo's rule).
- **Split.** Seed 20261209. Five trees per Belgian plot are held out (10), 20 are used to fit.
  All 9 Loobos trees are held out.
- **Synthetic trees.** 60 per comparison. Heights are drawn from the real trees in the comparison
  (±5%). Fit seeds 1–60, held-out Belgium seeds 1001–1060, Loobos seeds 2001–2060.
- **Fit.** Nelder–Mead over the 10 `ScotsPineHabit` parameters, minimising the sum of KS
  statistics on the fit trees, 260 evaluations.
- **Test.** Two-sample KS statistic on pooled values. p from 2,000 permutations of whole trees
  between the real and synthetic groups. Holm correction over the traits in each family at
  α = 0.05.
- **Failure.** The experiment fails if any trait is rejected on held-out trees after fitting,
  in either family.

## Result: fail

After fitting, KS still rejects 5 of 7 traits on the 10 held-out Belgian pines and all 3 on
Loobos, so by the rule above the experiment **fails**. The fit is a large improvement on the
hand-drawn hero form, and two traits now pass. The fitted parameters are not validated.

KS statistic D (lower is closer) with tree-permutation p, Holm-corrected at α = 0.05:

| Trait | Held-out Belgium, real median | Hero form, D | Fitted stand form, D | p | Rejected |
|---|---:|---:|---:|---:|:---:|
| `rel_diam` | 0.119 | 0.286 | **0.095** | 0.105 | no |
| `rel_len` | 0.029 | 0.544 | 0.313 | 0.0005 | yes |
| `rel_height` | 0.689 | 0.473 | 0.128 | 0.0005 | yes |
| `angle_deg` | 69.0° | 0.104 | 0.157 | 0.0005 | yes |
| `slenderness` (H/DBH) | 72.3 | 1.000 | **0.300** | 0.376 | no |
| `n_branches` | 53 | 1.000 | 0.483 | 0.012 | yes |
| `area_ratio` (forks ≥ 10 cm) | 1.048 | 0.879 | 0.445 | 0.0005 | yes |

| Loobos (second site) | Real median | Fitted stand form, D | p | Rejected |
|---|---:|---:|---:|:---:|
| `rel_len` | 0.030 | 0.355 | 0.0005 | yes |
| `rel_height` | 0.629 | 0.157 | 0.0005 | yes |
| `angle_deg` | 84.5° | 0.124 | 0.002 | yes |

Site control: real Loobos against the 20 Belgian fit trees is itself rejected on `rel_height`
(D = 0.229, p = 0.0005), so the Loobos family is a stricter bar than "matches one site".

What the fitted form still gets wrong:

- **Branch length.** Synthetic first-order branches are about twice as long at the median
  (0.065 vs 0.029 of height). Real stems carry many short stubs. The generator clamps limb reach
  at 8 cm and gives every limb four segments and side boughs, so it cannot make them.
- **Too regular.** Branch count per tree spans 53–60 against 41–90 in real trees, and slenderness
  66–79 against 56–88. Every synthetic tree gets the same number of limbs.
- **Fork ratios.** The fitted pipe exponent is 2.04, inside Eloy's 1.93–2.21. Measured at
  junctions, though, the engine's forks still carry more child cross-section than real ones
  (Σr²/r² median 1.09 vs 1.05). The pooled exponent over forks ≥ 20 cm is 4.6 against 2.8 real.
  The radius floors in `enforce_allometry_with_junction_margin` (`r_tip ≥ 0.96 · max child`)
  override the pipe sum at the junction.
- **Angles** are close (median 76° vs 69°) but the distribution is narrower than real.

Fit: 260 Nelder–Mead evaluations, summed KS on the fit trees from 2.014 (start) to 1.378. Best
habit, now the `form="stand"` defaults: `limbs=69, crown_base=0.462, limb_reach=0.136,
reach_taper=1.17, reach_spread=0.626, limb_pitch_deg=7.98, pitch_spread_deg=20.5,
twig_radius_m=0.00605, pipe_exponent=2.04, buckling_safety=1.78`. Raw numbers:
`results/baseline.json`, `results/fit.json`, `results/test.json`.

The hero form's stem radius comes from a fixed height formula plus a buckling floor. Its
height-to-DBH ratio is 15–19 (DBH 0.7–1.8 m for 15–28 m trees), where these pines measure 56–107
(DBH 0.13–0.45 m). It also needs a buckling safety of 4.35, and the fitted stand form
needs 1.78. So the engine's `auto_rig(buckling_margin=4.0)` lint warns on every realistic
stand-grown pine.

## Running

```bash
cargo build --release -p rootcause-cli
./experiments/scots_pine_qsm/fetch_data.sh
python3 experiments/scots_pine_qsm/run.py baseline   # hero form, results/baseline.json
python3 experiments/scots_pine_qsm/run.py fit        # results/fit.json
python3 experiments/scots_pine_qsm/run.py test       # results/test.json
```

Needs `numpy` and `scipy`. Engines run at low CPU priority, three at a time (`WORKERS=3`), and
restart every 25 trees: `tx reset` keeps old scenes on the undo stack, about 7 MB per tree.
Fit evaluations are cached in `results/fit_cache.jsonl`, so an interrupted fit resumes. The fit
took about 11 minutes on an M1 (8 cores).
