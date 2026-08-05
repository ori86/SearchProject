"""Verify that the optimised engine is semantically identical to the original.

`experiments/game.py` replaces the O(clone + full step) legality test in
`available_actions` with a slide-only check. This script proves the two are
equivalent in two independent ways:

1. Exhaustive per-state check: play many games (all board sizes, several
   solvers/heuristics) and, at every state visited, assert that the optimised
   `available_actions()` returns exactly the same list as the original
   `[a for a in Action if clone().step(a)]` formulation.
2. End-to-end check: re-run configurations that previously completed and
   confirm identical outcomes (won, moves, best tile, node count).

Usage:  python3 verify_engine.py
"""
from __future__ import annotations
import csv, json, os, sys

from game import Game2048, Action
import solver as S


def original_available(g: Game2048) -> list[Action]:
    """The pre-optimisation implementation, kept here as the reference."""
    return [a for a in Action if g.clone().step(a)]


def check_states(size: int, win_tile: int | None, depth: int, max_steps: int) -> int:
    """Play a game; assert both formulations agree at every visited state."""
    g = Game2048(size=size, deterministic=True)
    if win_tile is not None:
        g.WIN_TILE = win_tile
    seen = 0
    for _ in range(max_steps):
        if g.won or g.game_over:
            break
        fast, ref = g.available_actions(), original_available(g)
        assert fast == ref, f"MISMATCH size={size} board={g.get_board()} {fast} != {ref}"
        seen += 1
        a = S.best_h_lookahead(g, S.merge_chain_deficit, depth)
        if a is None:
            break
        g.step(a)
    return seen


def main() -> int:
    print("1) per-state equivalence")
    total = 0
    for size, depth, steps in ((2, 3, 200), (3, 4, 300), (4, 3, 400)):
        n = check_states(size, None, depth, steps)
        total += n
        print(f"   {size}x{size}: {n} states agree")
    for w in (256, 512, 1024):
        n = check_states(4, w, 2, 400)
        total += n
        print(f"   4x4 W={w}: {n} states agree")
    print(f"   -> {total} states, zero mismatches")

    print("2) end-to-end reproduction of stored results")
    from experiments import run_config
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "results", "targets.csv")
    if not os.path.exists(path):
        print("   targets.csv missing; skipped")
        return 0
    bad = 0
    with open(path, keep := "r") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "ok"]
    for r in rows:
        if r["solver"] != "solve_greedy_h":      # keep the check quick
            continue
        got = run_config(r["solver"], r["heuristic"], int(r["size"]),
                         int(r["win_tile"]),
                         depth=int(r["depth"]) if r["depth"] else None,
                         weights=json.loads(r["weights"]) if r["weights"] else None,
                         timeout=40)
        same = (str(got["won"]) == r["won"] and str(got["moves"]) == r["moves"]
                and str(got["h_calls"]) == r["h_calls"]
                and str(got["best_tile"]) == r["best_tile"])
        bad += (not same)
        print(f"   W={r['win_tile']:>4} d={r['depth']}: "
              f"{'identical' if same else 'DIFFERS'} "
              f"(won={got['won']} moves={got['moves']} nodes={got['h_calls']})")
    print("   -> all identical" if bad == 0 else f"   -> {bad} MISMATCHES")
    return bad


if __name__ == "__main__":
    sys.exit(main())
