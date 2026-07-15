"""Parallel driver for the weights grid: 2 concurrent runs, 20 s budget each."""
import itertools, json, time, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
import experiments as E

BUDGET = 20  # per-run seconds

def main():
    done = E.load_done("weights_grid")
    ups   = [1, 2, 4, 8, 16, 32, 64, 128]
    lefts = [1, 2, 4, 8]
    todo = []
    for up, left in itertools.product(ups, lefts):
        w = {"UP": up, "DOWN": 1, "LEFT": left, "RIGHT": 1}
        row = {"solver": "solve_det", "heuristic": "mcd", "size": 4,
               "win_tile": E.WEIGHT_TARGET, "depth": "", "weights": json.dumps(w)}
        if E._key(row) not in done:
            todo.append(w)
    E.log(f"{len(todo)} configs remaining")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=2) as ex:
        while todo and time.time() - t0 < 36 - BUDGET:
            batch, todo = todo[:2], todo[2:]
            futs = {ex.submit(E.run_config, "solve_det", "mcd", 4,
                              E.WEIGHT_TARGET, None, w, BUDGET): w for w in batch}
            for f in as_completed(futs):
                r = f.result()
                E.append_row("weights_grid", r)
                E.log(f"UP={futs[f]['UP']} LEFT={futs[f]['LEFT']}: "
                      f"{r['status']} won={r['won']} t={r['time_s']} nodes={r['h_calls']}")
    E.log(f"{len(todo)} still remaining")

if __name__ == "__main__":
    main()
