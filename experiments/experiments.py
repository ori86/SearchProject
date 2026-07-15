"""Experiment harness for the deterministic-2048 search project.

Wraps the partner's solvers (solver.py / game.py, copied unchanged into this
folder) with:
  * node-expansion counting (via heuristic-call wrapping + step counting)
  * wall-clock timing and per-run timeouts (separate process per run)
  * configurable win tile (256/512/1024/2048 on 4x4) and board size
  * CSV output, one row per (solver, heuristic, board, target, depth, weights)
  * resumability: configs already present in the CSV are skipped, so suites
    can be driven by repeated short invocations.

Because the game is fully deterministic, each configuration needs exactly one
run: there is no randomness to average over.

Usage:
    python3 experiments.py <suite>   # compare, depth, targets, weights, hill, final
    python3 experiments.py all
"""
from __future__ import annotations
import csv, itertools, json, os, sys, time
from multiprocessing import Process, Queue

import game as game_mod
import solver as solver_mod
from game import Game2048, Action

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

DEFAULT_TIMEOUT = 35  # seconds per run (sandbox shell calls are capped at 45 s)


# ── instrumentation ────────────────────────────────────────────────────────

class Counter:
    def __init__(self):
        self.h_calls = 0

def counted(h_fn, counter: Counter):
    def wrapped(g):
        counter.h_calls += 1
        return h_fn(g)
    return wrapped


def make_game(size: int, win_tile: int | None) -> Game2048:
    g = Game2048(size=size, deterministic=True)
    if win_tile is not None:
        g.WIN_TILE = win_tile
    return g


HEURISTICS = {
    "mcd":      solver_mod.merge_chain_deficit,
    "mcd_dist": solver_mod.merge_chain_deficit_dist,
    "null":     solver_mod.null_heuristic,
}


def _run_one(cfg: dict, q: Queue) -> None:
    """Executed in a child process; puts a result dict on q."""
    counter = Counter()
    h = counted(HEURISTICS[cfg["heuristic"]], counter)
    root = make_game(cfg["size"], cfg["win_tile"])
    t0 = time.perf_counter()
    try:
        if cfg["solver"] == "solve_det":
            weights = {Action[k]: v for k, v in cfg["weights"].items()}
            won, frames = solver_mod.solve_det(
                root, h, max_moves=cfg.get("max_moves", 2000), weights=weights)
        elif cfg["solver"] == "solve_greedy_h":
            won, frames = solver_mod.solve_greedy_h(
                root, h, depth=cfg["depth"], max_steps=cfg.get("max_steps", 4000))
        else:
            raise ValueError(cfg["solver"])
        elapsed = time.perf_counter() - t0
        last = frames[-1]
        best_tile = max(max(r) for r in last["board"])
        q.put({
            **{k: cfg[k] for k in ("solver", "heuristic", "size", "win_tile", "depth")},
            "weights": json.dumps(cfg["weights"]) if cfg["weights"] else "",
            "won": int(won),
            "moves": len(frames) - 1,
            "final_score": last["score"],
            "best_tile": best_tile,
            "h_calls": counter.h_calls,
            "time_s": round(elapsed, 3),
            "status": "ok",
        })
    except Exception as e:  # noqa: BLE001
        q.put({
            **{k: cfg[k] for k in ("solver", "heuristic", "size", "win_tile", "depth")},
            "weights": json.dumps(cfg["weights"]) if cfg["weights"] else "",
            "won": 0, "moves": 0, "final_score": 0, "best_tile": 0,
            "h_calls": counter.h_calls,
            "time_s": round(time.perf_counter() - t0, 3),
            "status": f"error:{type(e).__name__}",
        })


def run_config(solver: str, heuristic: str, size: int, win_tile: int | None,
               depth: int | None = None, weights: dict | None = None,
               timeout: int = DEFAULT_TIMEOUT) -> dict:
    cfg = {"solver": solver, "heuristic": heuristic, "size": size,
           "win_tile": win_tile if win_tile is not None
                       else Game2048._WIN_BY_SIZE.get(size, 2048),
           "depth": depth if depth is not None else "",
           "weights": weights or {}}
    q: Queue = Queue()
    p = Process(target=_run_one, args=(cfg, q))
    p.start()
    p.join(timeout)
    if p.is_alive():
        p.terminate(); p.join()
        return {**{k: cfg[k] for k in ("solver", "heuristic", "size", "win_tile", "depth")},
                "weights": json.dumps(cfg["weights"]) if cfg["weights"] else "",
                "won": 0, "moves": 0, "final_score": 0, "best_tile": 0,
                "h_calls": -1, "time_s": timeout, "status": "timeout"}
    return q.get()


FIELDS = ["solver", "heuristic", "size", "win_tile", "depth", "weights",
          "won", "moves", "final_score", "best_tile", "h_calls", "time_s", "status"]

KEY = ("solver", "heuristic", "size", "win_tile", "depth", "weights")


def _key(row: dict) -> tuple:
    return tuple(str(row[k]) for k in KEY)


def load_done(name: str) -> set[tuple]:
    path = os.path.join(RESULTS_DIR, f"{name}.csv")
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {_key(r) for r in csv.DictReader(f)}


def append_row(name: str, row: dict) -> None:
    path = os.path.join(RESULTS_DIR, f"{name}.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def run_and_log(name: str, done: set, label: str, **kw) -> dict | None:
    """Run one config unless already in the CSV; append result; return row."""
    cfg_row = {"solver": kw["solver"], "heuristic": kw["heuristic"],
               "size": kw["size"],
               "win_tile": kw["win_tile"] if kw.get("win_tile") is not None
                           else Game2048._WIN_BY_SIZE.get(kw["size"], 2048),
               "depth": kw.get("depth") if kw.get("depth") is not None else "",
               "weights": json.dumps(kw["weights"]) if kw.get("weights") else ""}
    if _key(cfg_row) in done:
        return None
    r = run_config(kw["solver"], kw["heuristic"], kw["size"], kw.get("win_tile"),
                   depth=kw.get("depth"), weights=kw.get("weights"),
                   timeout=kw.get("timeout", DEFAULT_TIMEOUT))
    append_row(name, r)
    done.add(_key(r))
    log(f"{label}: {r['status']} won={r['won']} tile={r['best_tile']} "
        f"t={r['time_s']}s nodes={r['h_calls']} moves={r['moves']}")
    return r


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


DEFAULT_W = {"UP": 64, "DOWN": 1, "LEFT": 2, "RIGHT": 1}


# ── suites ─────────────────────────────────────────────────────────────────

def suite_compare() -> None:
    """Complete IDA* vs greedy-h on all boards, all heuristics. Resumable."""
    done = load_done("compare")
    for size in (2, 3, 4):
        for hname in ("mcd", "mcd_dist", "null"):
            run_and_log("compare", done, f"compare det  s={size} h={hname}",
                        solver="solve_det", heuristic=hname, size=size,
                        win_tile=None, weights=DEFAULT_W)
            run_and_log("compare", done, f"compare grd4 s={size} h={hname}",
                        solver="solve_greedy_h", heuristic=hname, size=size,
                        win_tile=None, depth=4)


def suite_depth() -> None:
    """Greedy depth sweep on 3x3 and 4x4, both mcd heuristics. Resumable."""
    done = load_done("depth")
    for size in (3, 4):
        for hname in ("mcd", "mcd_dist"):
            for d in range(1, 9):
                run_and_log("depth", done, f"depth s={size} h={hname} d={d}",
                            solver="solve_greedy_h", heuristic=hname,
                            size=size, win_tile=None, depth=d)


def suite_targets() -> None:
    """Vary the win tile on 4x4: 256/512/1024/2048 for both solvers."""
    done = load_done("targets")
    for target in (256, 512, 1024, 2048):
        run_and_log("targets", done, f"target det {target}",
                    solver="solve_det", heuristic="mcd", size=4,
                    win_tile=target, weights=DEFAULT_W)
        run_and_log("targets", done, f"target grd {target}",
                    solver="solve_greedy_h", heuristic="mcd", size=4,
                    win_tile=target, depth=4)


# Weight experiments run at W=1024 — the hardest target solvable well inside
# the per-run budget with default weights — so every grid point gets a fair,
# fully-measured evaluation.
WEIGHT_TARGET = 1024

def suite_weights() -> None:
    """Grid sweep over UP and LEFT weights (DOWN=RIGHT=1 fixed). Resumable."""
    done = load_done("weights_grid")
    ups   = [1, 2, 4, 8, 16, 32, 64, 128]
    lefts = [1, 2, 4, 8]
    for up, left in itertools.product(ups, lefts):
        w = {"UP": up, "DOWN": 1, "LEFT": left, "RIGHT": 1}
        run_and_log("weights_grid", done, f"weights UP={up} LEFT={left}",
                    solver="solve_det", heuristic="mcd", size=4,
                    win_tile=WEIGHT_TARGET, weights=w, timeout=20)


def suite_hill() -> None:
    """Hill-climbing in weight space from the best grid point. Resumable —
    previously evaluated candidates are read from the CSV cache."""
    grid_path = os.path.join(RESULTS_DIR, "weights_grid.csv")
    start = dict(DEFAULT_W)
    if os.path.exists(grid_path):
        with open(grid_path) as f:
            rs = [r for r in csv.DictReader(f)
                  if r["status"] == "ok" and r["won"] == "1"]
        if rs:
            start = json.loads(min(rs, key=lambda r: int(r["h_calls"]))["weights"])
    log(f"hill start: {start}")

    # cache of evaluated weight vectors (from both grid and hill CSVs)
    cache: dict[str, float] = {}
    for name in ("weights_grid", "weights_hill"):
        p = os.path.join(RESULTS_DIR, f"{name}.csv")
        if os.path.exists(p):
            with open(p) as f:
                for r in csv.DictReader(f):
                    if r["win_tile"] == str(WEIGHT_TARGET):
                        cost = (int(r["h_calls"])
                                if r["status"] == "ok" and r["won"] == "1"
                                else float("inf"))
                        cache[r["weights"]] = cost

    done = load_done("weights_hill")

    def evaluate(w: dict) -> float:
        key = json.dumps(w)
        if key in cache:
            return cache[key]
        r = run_and_log("weights_hill", done, f"hill eval {w}",
                        solver="solve_det", heuristic="mcd", size=4,
                        win_tile=WEIGHT_TARGET, weights=w, timeout=20)
        cost = (r["h_calls"] if r and r["status"] == "ok" and r["won"]
                else float("inf"))
        cache[key] = cost
        return cost

    cur, cur_cost = dict(start), evaluate(start)
    log(f"hill init cost={cur_cost}")
    improved, it = True, 0
    while improved and it < 8:
        improved, it = False, it + 1
        for key in ("UP", "DOWN", "LEFT", "RIGHT"):
            for factor in (0.5, 2.0):
                cand = dict(cur)
                nv = max(1, int(round(cand[key] * factor)))
                if nv == cand[key]:
                    continue
                cand[key] = nv
                cost = evaluate(cand)
                if cost < cur_cost:
                    cur, cur_cost = cand, cost
                    improved = True
                    log(f"hill it{it}: improved {cur} cost={cost}")
    log(f"hill best: {cur} cost={cur_cost}")
    with open(os.path.join(RESULTS_DIR, "hill_best.json"), "w") as f:
        json.dump({"weights": cur, "h_calls": cur_cost,
                   "win_tile": WEIGHT_TARGET}, f)


def suite_final() -> None:
    """Best hill weights vs defaults on the full W=2048 game, budget 40 s."""
    done = load_done("final")
    best = dict(DEFAULT_W)
    p = os.path.join(RESULTS_DIR, "hill_best.json")
    if os.path.exists(p):
        best = json.load(open(p))["weights"]
    for label, w in (("default", DEFAULT_W), ("tuned", best)):
        if json.dumps(w) == json.dumps(DEFAULT_W) and label == "tuned":
            log("tuned == default; skipping duplicate")
            continue
        run_and_log("final", done, f"final {label} {w}",
                    solver="solve_det", heuristic="mcd", size=4,
                    win_tile=2048, weights=w, timeout=40)


SUITES = {"compare": suite_compare, "depth": suite_depth,
          "targets": suite_targets, "weights": suite_weights,
          "hill": suite_hill, "final": suite_final}

if __name__ == "__main__":
    names = sys.argv[1:] or ["all"]
    if names == ["all"]:
        names = ["compare", "depth", "targets", "weights", "hill", "final"]
    for n in names:
        log(f"=== suite {n} ===")
        SUITES[n]()
    log("done")
