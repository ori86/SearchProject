# Experiments

Reproducible experiment harness for the DET2048 project report.

- `game.py`, `solver.py` — unchanged copies of the solver code (`curr_version/2048solver`).
- `experiments.py` — runs all experiment suites; one CSV row per configuration.
  Each run executes in its own process with a wall-clock timeout.
  `python3 experiments.py compare depth targets weights hill` (or `all`).
- `plots.py` — builds all report figures from `results/*.csv` into `figures/`.
- `results/` — raw CSVs + `run.log`.
- `figures/` — PDF figures used by `report/report.tex`.

Metrics per run: `won`, `moves`, `final_score`, `best_tile`,
`h_calls` (heuristic evaluations ≈ nodes visited), `time_s`, `status`
(`ok` / `timeout`). The game is deterministic, so every configuration is a
single exact run — no averaging needed.

Suites:
- `compare` — solve_det vs solve_greedy_h (depth 4) × {mcd, mcd_dist, null} × boards 2/3/4.
- `depth` — greedy depths 1–8 on 3×3 and 4×4, both mcd variants.
- `targets` — 4×4 with win tile 256/512/1024/2048, both solvers.
- `weights` — grid over w(UP)∈{1..128}, w(LEFT)∈{1..8} for solve_det 4×4.
- `hill` — hill-climbing in weight space from the best grid point.
