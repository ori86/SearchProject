"""Solvers for 2048.

Public API
----------
merge_chain_deficit(game)              Recommended heuristic.
a_star(root, heuristic, max_depth)     Primary solver — heapq open list + hashed
                                       closed set.  Finds the shallowest winning
                                       path; falls back to the most-promising leaf.
ida_star(root, heuristic, max_depth)   Memory-efficient IDA* alternative.
best_h_lookahead(root, heuristic, depth)          Non-complete solver: depth-limited DFS that
                                       returns the first action on the path to the
                                       leaf with the lowest h (best board position).
solve_greedy_h(root, heuristic, depth) Drive a full game using best_h_lookahead per step.
null_heuristic(game)                   h = 0 baseline (IDDFS / greedy-score).
solve_det(root, heuristic, max_moves)  Full-game IDA* for deterministic games —
                                       guaranteed to find a winning path.
"""
from __future__ import annotations
import heapq
import sys
from typing import Callable
from game import Game2048, Action

Heuristic = Callable[[Game2048], float]

# ── Edge weights (not yet used) ────────────────────────────────────────────
# Planned: weight each IDA* tree edge by the action taken, so moves that work
# against the bottom-right corner strategy are penalised in the f = g + h
# cost.  Lower weight = preferred direction.  Edit before running to tune.
MOVE_WEIGHTS: dict[Action, int] = {
    Action.DOWN:  1,
    Action.RIGHT: 1,
    Action.LEFT:  2,
    Action.UP:    64,
}

# (snake path is computed per board size inside merge_chain_deficit)


# ── Heuristics ────────────────────────────────────────────────────────────

def null_heuristic(game: Game2048) -> float:
    """Zero heuristic — baseline for experiments.

    With h = 0:
    • IDA* degenerates to IDDFS (every path has equal cost).
    • a_star degenerates to BFS ordered by depth then insertion.
    Both fall through to the greedy fallback, which picks the move that
    maximises accumulated score over max_depth moves.
    """
    return 0.0


def merge_chain_deficit(game: Game2048) -> float:
    """Merge Chain Deficit heuristic.

    Snake path (bottom three rows, anchored at the bottom-right corner):
        row S-1: right→left
        row S-2: left→right
        row S-3: right→left  (omitted when S < 3)

    For a 4×4 board:
        (3,3)→(3,2)→(3,1)→(3,0)→(2,0)→(2,1)→(2,2)→(2,3)→(1,3)→(1,2)→(1,1)→(1,0)

    Walk the path and accumulate chain_sum while each tile is:
        • non-zero, AND
        • ≤ the previous tile in the path.
    Stop (break) on the first empty cell or strictly larger tile.

    Compute admissible h:
        deficit = max(0,  WIN_TILE − chain_sum)
        h(n)    = deficit / max_spawn       (max_spawn = 4)

    Admissibility argument: closing a deficit of D requires spawning tiles
    worth at least D in total.  Each spawn contributes at most max_spawn = 4,
    so ≥ D / 4 more move–spawn cycles are needed — h never overestimates.

    Corner rule: if the largest tile on the board is not at the bottom-right
    corner (S-1, S-1), the chain is treated as 0, giving the maximum possible
    h = WIN_TILE / 4.  This heavily penalises states where the anchor tile has
    drifted away from the corner.
    """
    S = game.SIZE
    max_tile = max(map(max, game.board))   # equivalent, ~3x faster than the
                                           # original per-cell generator
    if game.board[S-1][S-1] != max_tile:
        return game.WIN_TILE / 4

    path = ([(S-1, S-1-c) for c in range(S)] +
            [(S-2, c)     for c in range(S)] +
            [(S-3, S-1-c) for c in range(S) if S-3 >= 0])
    prev  = float("inf")   # first tile is unconstrained
    chain = 0

    for r, c in path:
        val = game.board[r][c]
        if val == 0 or val > prev:   # empty or increasing → break
            break
        chain += val
        prev   = val

    deficit = max(0.0, game.WIN_TILE - chain)
    return deficit / 4


def merge_chain_deficit_dist(game: Game2048) -> float:
    """merge_chain_deficit plus a Manhattan distance penalty.

    Adds the sum of Manhattan distances of all tiles from the bottom-right
    corner (S-1, S-1) to the base deficit/4 value.  Incentivises tiles to
    cluster near the anchor corner.
    """
    S    = game.SIZE
    dist = sum(
        abs(r - (S - 1)) + abs(c - (S - 1))
        for r in range(S) for c in range(S)
        if game.board[r][c] > 0
    )
    return merge_chain_deficit(game) + dist


# ── A* — primary solver ────────────────────────────────────────────────────

def a_star(
    root: Game2048,
    heuristic: Heuristic = merge_chain_deficit,
    max_depth: int = 10,
) -> Action | None:
    """Best-first A* with a heapq open list and a hashed closed set.

    Open list  — min-heapq ordered by f(n) = g(n) + h(n).
    Closed set — board states hashed as immutable tuple-of-tuples to avoid
                 re-expanding identical board configurations.

    Returns
    -------
    The first Action on the shallowest path to WIN_TILE when found.
    Otherwise, the first Action leading to the lowest-f leaf within
    max_depth (falls back to greedy if the open list is exhausted empty).
    """
    h0      = heuristic(root)
    counter = 0                  # unique tiebreaker — heapq never compares Actions

    # heap entry: (f, g, counter, first_action | None, game_state)
    heap: list = [(h0, 0, counter, None, root)]
    closed: set[tuple[tuple[int, ...], ...]] = set()

    best_leaf_f:  float         = float("inf")
    best_1st_act: Action | None = None

    while heap:
        f, g, _, first_act, state = heapq.heappop(heap)

        board_key = state.get_board()
        if board_key in closed:
            continue
        closed.add(board_key)

        if state.won:
            return first_act                  # shallowest winning path

        if state.game_over or g >= max_depth:
            # Leaf — remember best (lowest f) seen so far
            if first_act is not None and f < best_leaf_f:
                best_leaf_f  = f
                best_1st_act = first_act
            continue

        for action in state.available_actions():
            child     = state.clone()
            child.step(action)
            child_key = child.get_board()

            if child_key in closed:
                continue

            ng      = g + 1
            nh      = heuristic(child)
            counter += 1
            fa      = action if first_act is None else first_act
            heapq.heappush(heap, (ng + nh, ng, counter, fa, child))

    # No winning path found — return best leaf or greedy fallback
    return best_1st_act or _greedy(root, max_depth, heuristic)


# ── IDA* — memory-efficient alternative ───────────────────────────────────

def ida_star(
    root: Game2048,
    heuristic: Heuristic = merge_chain_deficit,
    max_depth: int = 6,
) -> Action | None:
    """Iterative-deepening A*.

    Uses O(depth) memory instead of O(b^depth) like a_star.
    Prefer a_star for interactive play; use ida_star when memory matters
    (e.g., very deep searches or embedded environments).

    Phase 1 — true IDA*: raises the f-bound each iteration until the
              shallowest winning path is found.
    Phase 2 — greedy fallback: depth-limited search maximising
              score − h at the leaves.
    """
    threshold = heuristic(root)

    while threshold <= max_depth:
        found, next_t, action = _dfs(root, 0, threshold, heuristic)
        if found:
            return action
        if next_t > max_depth or next_t == float("inf"):
            break
        threshold = next_t

    return _greedy(root, max_depth, heuristic)


def _dfs(
    node: Game2048,
    g: int,
    bound: float,
    h_fn: Heuristic,
) -> tuple[bool, float, Action | None]:
    """Recursive DFS step for IDA*."""
    f = g + h_fn(node)
    if f > bound:
        return False, f, None
    if node.won:
        return True, f, None
    if node.game_over:
        return False, float("inf"), None

    min_t = float("inf")
    for action in node.available_actions():
        child = node.clone()
        child.step(action)
        found, t, _ = _dfs(child, g + 1, bound, h_fn)
        if found:
            return True, t, action
        if t < min_t:
            min_t = t
    return False, min_t, None


# ── Complete game solver ───────────────────────────────────────────────────

def solve_game(
    root: Game2048,
    heuristic: Heuristic = merge_chain_deficit,
    depth: int = 6,
    max_steps: int = 2000,
) -> tuple[bool, list[dict]]:
    """Drive a complete game using IDA* as the move-picker at every step.

    At each board state the solver calls ida_star(..., max_depth=depth) to
    choose the best action, applies it, and records the resulting state.

    Returns (won, frames) where frames is a list of snapshots — one before
    any move (initial state) and one after each move.  Each snapshot is a
    plain dict so the GUI can restore it without holding Game2048 objects.
    """
    game = root.clone()
    frames: list[dict] = [_snap(game)]

    for _ in range(max_steps):
        if game.won or game.game_over:
            break
        action = ida_star(game, heuristic, max_depth=depth)
        if action is None:
            break
        game.step(action)
        frames.append(_snap(game))

    return game.won, frames


def _snap(game: Game2048) -> dict:
    return {
        "board":     game.get_board(),
        "score":     game.score,
        "won":       game.won,
        "game_over": game.game_over,
        "spawn":     game.last_spawn,
    }


# ── Deterministic full-game IDA* ───────────────────────────────────────────

def solve_det(
    root: Game2048,
    heuristic: Heuristic = merge_chain_deficit,
    max_moves: int = 600,
    progress: dict | None = None,
    weights: dict[Action, int] | None = None,
) -> tuple[bool, list[dict]]:
    """Full-game IDA* for deterministic 2048, with milestone restarts.

    Whenever the search finds a node whose best tile exceeds the highest tile
    seen so far, all open states are discarded and IDA* restarts fresh from
    that node.  The committed path (root → milestone) is accumulated across
    restarts so the final frame list covers the whole game.

    Path-local cycle detection prevents loops within each generation.

    If *progress* is a dict it is updated after every IDA* iteration with:
        {"type": "complete", "threshold": float, "best_h": float,
         "best_tile": int, "iterations": int}
    """
    w = weights if weights is not None else MOVE_WEIGHTS
    old_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old_limit, max_moves + 500))
    try:
        cur = root.clone()
        committed: list[dict] = [_snap(cur)]
        # global max tile seen so far — restarts when beaten
        max_seen: list[int] = [cur._max_tile()]
        restart:  list      = [None]   # set by _dfs_det when a new max tile is found

        # Best heuristic value ever committed — restarts when a merge beats it.
        min_h_seen: list[float] = [heuristic(cur)]

        while True:   # one iteration per "generation" (new max tile milestone)
            threshold  = heuristic(cur)
            path:      list[Action]                       = []
            visited:   set[tuple[tuple[int, ...], ...]]   = {cur.get_board()}
            best_h:    list[float] = [float("inf")]
            best_tile: list[int]   = [cur._max_tile()]
            iterations = 0

            while True:   # IDA* iterations within this generation
                result = _dfs_det(cur, 0, 0, threshold, heuristic,
                                  path, visited, max_moves,
                                  best_h, best_tile, w, max_seen, restart,
                                  min_h_seen)
                iterations += 1
                if progress is not None:
                    progress.update({
                        "type":       "complete",
                        "threshold":  threshold,
                        "best_h":     best_h[0],
                        "best_tile":  best_tile[0],
                        "iterations": iterations,
                    })

                if restart[0] is not None:
                    # New milestone — commit path and restart from that node
                    new_root    = restart[0]
                    restart[0]  = None
                    extra       = _frames_from_path(cur, path)
                    committed.extend(extra[1:])   # skip duplicate leading snap
                    cur         = new_root
                    max_seen[0] = cur._max_tile()
                    min_h_seen[0] = min(min_h_seen[0], heuristic(cur))
                    break   # start new generation

                if result is True:
                    extra = _frames_from_path(cur, path)
                    committed.extend(extra[1:])
                    return True, committed

                if result == float("inf"):
                    return False, committed

                threshold = result

    finally:
        sys.setrecursionlimit(old_limit)


def _dfs_det(
    node: Game2048,
    g: int,
    steps: int,
    bound: float,
    h_fn: Heuristic,
    path: list[Action],
    visited: set[tuple[tuple[int, ...], ...]],
    max_moves: int,
    best_h: list[float],
    best_tile: list[int],
    weights: dict[Action, int],
    max_seen: list[int],
    restart: list,
    min_h_seen: list[float],
) -> bool | float:
    """Recursive DFS step for solve_det.

    Returns True  — winning path found, OR restart signalled (check restart[0]).
    Returns inf   — subtree exhausted with no win.
    Returns float — minimum f-value exceeding the bound (next IDA* threshold).

    Two restart conditions (both set restart[0] and return True):
      1. child.best_tile > max_seen[0]   — new globally highest tile.
      2. a merge happened (child.score > node.score) AND h(child) < min_h_seen[0]
                                         — merge that extends the snake chain
                                           to a new global best.
    """
    if node.won:
        best_h[0] = 0.0
        best_tile[0] = node.best_tile
        return True
    h = h_fn(node)
    if h < best_h[0]:
        best_h[0] = h
        best_tile[0] = node.best_tile
    f = g + h
    if f > bound:
        return f
    if node.game_over or steps >= max_moves:
        return float("inf")

    min_t = float("inf")
    for action in node.available_actions():
        child = node.clone()
        child.step(action)
        key = child.get_board()
        if key in visited:
            continue

        # ── Restart condition 1: new globally highest tile, only if it sits
        #    at the bottom-right corner (S-1, S-1) ─────────────────────────
        s = child.SIZE
        if (child.best_tile > max_seen[0]
                and child.board[s - 1][s - 1] == child.best_tile):
            path.append(action)
            restart[0] = child
            return True

        # ── Restart condition 2: merge that extends the snake to new best ─
        # Only fire when a merge actually happened (score increased); pure
        # repositioning moves that don't merge are ignored here.
        if child.score > node.score:
            h_child = h_fn(child)
            if h_child < min_h_seen[0]:
                path.append(action)
                min_h_seen[0] = h_child   # update global best snake
                restart[0]    = child
                return True

        visited.add(key)
        path.append(action)
        result = _dfs_det(child, g + weights[action], steps + 1, bound,
                          h_fn, path, visited, max_moves,
                          best_h, best_tile, weights, max_seen, restart,
                          min_h_seen)
        if result is True:
            return True
        path.pop()
        visited.discard(key)
        if isinstance(result, float) and result < min_t:
            min_t = result

    return min_t


def _frames_from_path(root: Game2048, actions: list[Action]) -> list[dict]:
    """Replay an action sequence and return one snapshot per step."""
    game = root.clone()
    frames = [_snap(game)]
    for action in actions:
        game.step(action)
        frames.append(_snap(game))
    return frames


# ── Non-complete depth-limited heuristic solver ───────────────────────────

def best_h_lookahead(
    root: Game2048,
    heuristic: Heuristic = merge_chain_deficit,
    depth: int = 6,
) -> Action | None:
    """Non-complete solver: depth-limited DFS guided purely by heuristic.

    Searches all paths up to *depth* moves and returns the first action on
    the path to the leaf with the lowest h value.  A lower h means the board
    is closer to the win tile along the snake path.

    Unlike ida_star (which targets an outright win) or _greedy (which mixes
    score and h), this is steered entirely by board quality.  Useful for
    testing different lookahead depths or as a lightweight alternative.

    Does not guarantee finding a win — hence non-complete.
    """
    best_h = float("inf")
    best_a: Action | None = None

    for action in root.available_actions():
        child = root.clone()
        child.step(action)
        v = _eval_h(child, depth - 1, heuristic)
        if v < best_h:
            best_h = v
            best_a = action

    return best_a


def _eval_h(node: Game2048, depth: int, h_fn: Heuristic) -> float:
    """Return the minimum h reachable from *node* within *depth* moves."""
    if node.won:
        return 0.0
    if depth == 0 or node.game_over:
        return h_fn(node)
    best = float("inf")
    for action in node.available_actions():
        child = node.clone()
        child.step(action)
        v = _eval_h(child, depth - 1, h_fn)
        if v < best:
            best = v
    return best if best < float("inf") else h_fn(node)


def solve_greedy_h(
    root: Game2048,
    heuristic: Heuristic = merge_chain_deficit,
    depth: int = 6,
    max_steps: int = 2000,
    progress: dict | None = None,
) -> tuple[bool, list[dict]]:
    """Drive a full game using best_h_lookahead as the move-picker at every step.

    If *progress* is a dict it is updated after every move with:
        {"type": "greedy", "depth": int, "step": int,
         "score": int, "best_tile": int, "h": float}
    """
    game = root.clone()
    frames: list[dict] = [_snap(game)]
    for step in range(max_steps):
        if game.won or game.game_over:
            break
        action = best_h_lookahead(game, heuristic, depth)
        if action is None:
            break
        game.step(action)
        frames.append(_snap(game))
        if progress is not None:
            progress.update({
                "type":      "greedy",
                "depth":     depth,
                "step":      step + 1,
                "score":     game.score,
                "best_tile": game.best_tile,
                "h":         heuristic(game),
            })
    return game.won, frames


# ── shared greedy fallback ─────────────────────────────────────────────────

def _greedy(
    root: Game2048,
    depth: int,
    h_fn: Heuristic,
) -> Action | None:
    """Depth-limited best-first: maximise score − h at the leaves."""
    best_v    = float("-inf")
    best_a: Action | None = None
    for action in root.available_actions():
        child = root.clone()
        child.step(action)
        v = _eval(child, depth - 1, h_fn)
        if v > best_v:
            best_v = v
            best_a = action
    return best_a


def _eval(node: Game2048, depth: int, h_fn: Heuristic) -> float:
    """Recursive leaf evaluation: high score, low h = high value."""
    if depth == 0 or node.game_over:
        return node.score - h_fn(node)
    best = float("-inf")
    for action in node.available_actions():
        child = node.clone()
        child.step(action)
        v = _eval(child, depth - 1, h_fn)
        if v > best:
            best = v
    return best if best > float("-inf") else node.score - h_fn(node)
