"""Re-run every configuration that timed out, with a much larger budget.

Reads results/*.csv, finds rows with status=timeout, and re-runs each with
BIG_TIMEOUT seconds. New rows are appended; downstream loaders keep the last
row per configuration, so a successful retry supersedes the old timeout.
Two runs execute concurrently (the machine has 2 cores).
"""
import json, os, sys, time
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
import experiments as E

BIG_TIMEOUT = int(os.environ.get("BIG_TIMEOUT", "300"))
KEY = ["solver", "heuristic", "size", "win_tile", "depth", "weights"]
# report-critical suites first, weight landscape afterwards
ORDER = ["compare", "depth", "final", "weights_grid", "weights_hill"]
LEDGER = "results/retried.json"        # configs already retried on the fast engine


def _ledger():
    return set(json.load(open(LEDGER))) if os.path.exists(LEDGER) else set()


def _mark(sig):
    s = _ledger(); s.add(sig)
    json.dump(sorted(s), open(LEDGER, "w"))


def _sig(j):
    return "|".join(str(j[k]) for k in
                    ("suite", "solver", "heuristic", "size", "win_tile", "depth", "weights"))


def pending(name):
    p = f"results/{name}.csv"
    if not os.path.exists(p):
        return []
    df = pd.read_csv(p, keep_default_na=False)  # "null" is a heuristic name
    df["weights"] = df["weights"].fillna("")
    df = df.drop_duplicates(subset=KEY, keep="last")
    out = []
    for _, r in df[df.status == "timeout"].iterrows():
        out.append({
            "suite": name,
            "solver": r["solver"],
            "heuristic": r["heuristic"],
            "size": int(r["size"]),
            "win_tile": int(r["win_tile"]),
            "depth": None if str(r["depth"]) in ("-1", "", "nan") else int(float(r["depth"])),
            "weights": json.loads(r["weights"]) if r["weights"] else None,
        })
    return out


def main():
    done_sigs = _ledger()
    jobs = [j for n in ORDER for j in pending(n) if _sig(j) not in done_sigs]
    E.log(f"{len(jobs)} timed-out configs still pending; "
          f"retrying at {BIG_TIMEOUT}s each on the optimised engine")
    jobs = jobs[:2]                     # one pair per invocation (2 cores)
    if not jobs:
        E.log("nothing left to retry")
        return
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = {}
        for j in jobs:
            f = ex.submit(E.run_config, j["solver"], j["heuristic"], j["size"],
                          j["win_tile"], j["depth"], j["weights"], BIG_TIMEOUT)
            futs[f] = j
        for f in as_completed(futs):
            j = futs[f]
            _mark(_sig(j))
            try:
                r = f.result()
            except Exception as e:
                E.log(f"{j['suite']} ERROR {type(e).__name__}: {e}")
                continue
            E.append_row(j["suite"], r)
            E.log(f"[{j['suite']}] {j['solver']} h={j['heuristic']} s={j['size']} "
                  f"W={j['win_tile']} d={j['depth']} w={j['weights']}: "
                  f"{r['status']} won={r['won']} tile={r['best_tile']} "
                  f"t={r['time_s']}s nodes={r['h_calls']} moves={r['moves']}")
    E.log("boost done")


if __name__ == "__main__":
    main()
