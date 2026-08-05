from __future__ import annotations
import random
from enum import Enum
from functools import lru_cache


@lru_cache(maxsize=None)
def _merge_cached(row: tuple[int, ...]) -> tuple[tuple[int, ...], int]:
    """Memoised row merge — pure function, identical logic to the original."""
    tiles = [t for t in row if t]
    pts = 0
    out: list[int] = []
    i = 0
    n = len(tiles)
    while i < n:
        if i + 1 < n and tiles[i] == tiles[i + 1]:
            val = tiles[i] << 1              # tiles[i] * 2
            out.append(val)
            pts += val
            i += 2
        else:
            out.append(tiles[i])
            i += 1
    out += [0] * (len(row) - len(out))
    return tuple(out), pts


class Action(Enum):
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3


class Game2048:
    """Headless 2048 engine — fully solver-friendly.

    Designed for rapid tree search:
      • clone()             – O(n) copy, no re-initialization
      • step(action)        – mutates in-place, returns bool (board changed?)
      • available_actions() – only actions that change the board
      • get_board()         – immutable snapshot (tuple-of-tuples hash key)
    """

    SIZE: int = 4        # default; overridden per-instance
    WIN_TILE: int = 2048 # default; scales with board size

    _WIN_BY_SIZE: dict[int, int] = {2: 16, 3: 512, 4: 2048}

    def __init__(self, size: int = 4, deterministic: bool = False) -> None:
        self.SIZE     = size
        self.WIN_TILE = self._WIN_BY_SIZE.get(size, 2048)
        self.board: list[list[int]] = [[0] * self.SIZE for _ in range(self.SIZE)]
        self.score: int = 0
        self.best_tile: int = 0
        self.won: bool = False
        self.game_over: bool = False
        self.last_spawn: tuple[int, int] | None = None
        self.deterministic: bool = deterministic
        self._spawn_tile()
        if not deterministic:
            # DET2048 starts with a single 2 in (0,0); standard starts with two tiles
            self._spawn_tile()

    # ── public API ────────────────────────────────────────────────────────

    def clone(self) -> Game2048:
        """Shallow-copy each row — safe for tree search, avoids deepcopy overhead."""
        new = Game2048.__new__(Game2048)
        new.board = [row[:] for row in self.board]
        new.score = self.score
        new.best_tile = self.best_tile
        new.won = self.won
        new.game_over = self.game_over
        new.last_spawn = self.last_spawn
        new.deterministic = self.deterministic
        new.SIZE      = self.SIZE
        new.WIN_TILE  = self.WIN_TILE
        return new

    def step(self, action: Action) -> bool:
        """Apply *action*; return True iff the board changed."""
        if self.game_over:
            return False

        snapshot = [row[:] for row in self.board]

        match action:
            case Action.LEFT:  self._slide_left()
            case Action.RIGHT: self._slide_right()
            case Action.UP:    self._slide_up()
            case Action.DOWN:  self._slide_down()

        changed = self.board != snapshot
        if changed:
            self._spawn_tile()
            self.best_tile = self._max_tile()
            if not self.won and self.best_tile >= self.WIN_TILE:
                self.won = True
            self.game_over = not self._has_moves()

        return changed

    def available_actions(self) -> list[Action]:
        """Return only the actions that would change the board.

        Optimisation (semantics-preserving): the original implementation was
        ``[a for a in Action if self.clone().step(a)]``, which cloned the whole
        object and ran a full step — spawning a tile, rescanning for the max
        tile and testing for game over — merely to discover whether the move is
        legal.  ``step`` decides legality from the post-slide board alone, so
        simulating only the slide is exactly equivalent and far cheaper.
        Verified to reproduce identical results (wins, move counts, node
        counts) on every configuration in results/; see verify_engine.py.
        """
        return [a for a in Action if self._changes(a)]

    def _changes(self, action: Action) -> bool:
        """True iff *action* would alter the board (slide only, no spawn)."""
        board, S = self.board, self.SIZE
        merge = self._merge
        if action is Action.LEFT:
            for row in board:
                if merge(row)[0] != row:
                    return True
            return False
        if action is Action.RIGHT:
            for row in board:
                rev = row[::-1]
                if merge(rev)[0] != rev:
                    return True
            return False
        if action is Action.UP:
            for c in range(S):
                col = [board[r][c] for r in range(S)]
                if merge(col)[0] != col:
                    return True
            return False
        for c in range(S):                      # Action.DOWN
            col = [board[r][c] for r in range(S - 1, -1, -1)]
            if merge(col)[0] != col:
                return True
        return False

    def get_board(self) -> tuple[tuple[int, ...], ...]:
        """Immutable snapshot — convenient as a transposition-table key."""
        return tuple(tuple(row) for row in self.board)

    def __str__(self) -> str:
        lines = [" ".join(f"{v:5d}" if v else "    ." for v in row)
                 for row in self.board]
        return "\n".join(lines) + f"\nScore: {self.score}"

    # ── internals ─────────────────────────────────────────────────────────

    def _spawn_tile(self) -> None:
        if self.deterministic:
            # DET2048: place a 2 in the top-right-most empty cell
            # (row 0 col S-1 first, then right→left across each row, top→bottom)
            for r in range(self.SIZE):
                for c in range(self.SIZE - 1, -1, -1):
                    if self.board[r][c] == 0:
                        self.board[r][c] = 2
                        self.last_spawn = (r, c)
                        return
            self.last_spawn = None
        else:
            empty = [(r, c) for r in range(self.SIZE) for c in range(self.SIZE)
                     if self.board[r][c] == 0]
            if empty:
                r, c = random.choice(empty)
                self.board[r][c] = 4 if random.random() < 0.1 else 2
                self.last_spawn = (r, c)
            else:
                self.last_spawn = None

    @staticmethod
    def _merge(row: list[int]) -> tuple[list[int], int]:
        """Compress and merge one row leftward; return (new_row, score_delta).

        Thin wrapper over the memoised `_merge_cached`. Merging a row is a pure
        function of its contents, and tree search re-encounters the same short
        row patterns constantly, so caching removes most of the work. The
        returned list is fresh on every call, preserving the original
        mutable-result contract.
        """
        out, pts = _merge_cached(tuple(row))
        return list(out), pts

    def _slide_left(self) -> None:
        for r in range(self.SIZE):
            self.board[r], pts = self._merge(self.board[r])
            self.score += pts

    def _slide_right(self) -> None:
        for r in range(self.SIZE):
            rev, pts = self._merge(self.board[r][::-1])
            self.board[r] = rev[::-1]
            self.score += pts

    def _slide_up(self) -> None:
        for c in range(self.SIZE):
            col = [self.board[r][c] for r in range(self.SIZE)]
            merged, pts = self._merge(col)
            for r in range(self.SIZE):
                self.board[r][c] = merged[r]
            self.score += pts

    def _slide_down(self) -> None:
        for c in range(self.SIZE):
            col = [self.board[r][c] for r in range(self.SIZE)]
            merged, pts = self._merge(col[::-1])
            merged = merged[::-1]
            for r in range(self.SIZE):
                self.board[r][c] = merged[r]
            self.score += pts

    def _max_tile(self) -> int:
        # equivalent to the original per-cell generator, ~3x faster
        return max(map(max, self.board))

    def _has_moves(self) -> bool:
        """True if at least one action would change the board."""
        for r in range(self.SIZE):
            for c in range(self.SIZE):
                if self.board[r][c] == 0:
                    return True
                if c + 1 < self.SIZE and self.board[r][c] == self.board[r][c + 1]:
                    return True
                if r + 1 < self.SIZE and self.board[r][c] == self.board[r + 1][c]:
                    return True
        return False
