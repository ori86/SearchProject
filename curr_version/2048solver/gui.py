#!/usr/bin/env python3
"""Pygame GUI for 2048 — 2×2 / 3×3 / 4×4 deterministic, Complete / Greedy solver."""
from __future__ import annotations

import sys
import time
import threading
import pygame
from game import Game2048, Action
from solver import (merge_chain_deficit, merge_chain_deficit_dist,
                    solve_det, solve_greedy_h, MOVE_WEIGHTS)

# ── Window & fixed board area ─────────────────────────────────────────────
WIN_W, WIN_H = 700, 1040
BOARD_AREA   = 672   # board is always rendered into this square
BOARD_X      = (WIN_W - BOARD_AREA) // 2   # 14
BOARD_Y      = 158

# ── Palette ───────────────────────────────────────────────────────────────
C_BG        = (250, 248, 239)
C_BOARD     = (187, 173, 160)
C_EMPTY     = (205, 193, 180)
C_TITLE     = (119, 110, 101)
C_SUB       = (119, 110, 101)
C_HINT      = (150, 143, 136)
C_TEXT_DK   = (119, 110, 101)
C_TEXT_LT   = (249, 246, 242)
C_SCORE_BG  = (187, 173, 160)
C_SCORE_LBL = (238, 228, 218)
C_SCORE_VAL = (255, 255, 255)
C_BTN_BG    = (143, 122, 102)
C_BTN_TEXT  = (249, 246, 242)
C_WIN_HEAD  = (237, 194,  46)
C_ACTIVE_BG = (237, 194,  46)   # gold — active size / DET button
C_ACTIVE_TX = (119, 110, 101)
C_SOLVER_ON = ( 97, 168,  97)   # green — auto-solver running

TILE_COLORS: dict[int, tuple[int, int, int]] = {
    2:    (238, 228, 218),
    4:    (237, 224, 200),
    8:    (242, 177, 121),
    16:   (245, 149,  99),
    32:   (246, 124,  95),
    64:   (246,  94,  59),
    128:  (237, 207, 114),
    256:  (237, 204,  97),
    512:  (237, 200,  80),
    1024: (237, 197,  63),
    2048: (237, 194,  46),
}

# ── Animation & timing ────────────────────────────────────────────────────
APPEAR_MS  = 120
POP_MS     = 100
FPS        = 60
REPLAY_DELAY = 0.10   # seconds between frames during solve replay


# ── Layout helpers ────────────────────────────────────────────────────────

def _tile_layout(size: int) -> tuple[int, int, int, int]:
    """Return (gap, cell_px, board_px, x_offset) for *size*×*size* board.

    Everything is computed to fit within BOARD_AREA.  The tiny remainder
    (≤ size-1 pixels for non-divisible sizes) is centred via x_offset.
    """
    gap  = 14
    cell = (BOARD_AREA - (size + 1) * gap) // size
    px   = size * cell + (size + 1) * gap
    off  = (BOARD_AREA - px) // 2
    return gap, cell, px, off


def _ease_out(t: float) -> float:
    return 1.0 - (1.0 - t) ** 3


def _ease_bell(t: float) -> float:
    """Scale peaks at t=0.5 (merge pop)."""
    return 1.0 + 0.25 * (1.0 - abs(2.0 * t - 1.0))


def _rrect(surf: pygame.Surface, color: tuple,
           rect: pygame.Rect, r: int = 7) -> None:
    r = min(r, rect.w // 2, rect.h // 2)
    pygame.draw.rect(surf, color, rect, border_radius=max(0, r))


# ── GUI ───────────────────────────────────────────────────────────────────

class GUI:
    def __init__(self) -> None:
        pygame.init()
        self.screen = pygame.display.set_mode((WIN_W, WIN_H))
        pygame.display.set_caption("2048")
        self._set_icon()

        self._fonts: dict[tuple[int, bool], pygame.font.Font] = {}
        self.clock  = pygame.time.Clock()

        self._size:     int  = 4
        self._mode:     str  = "complete"   # "complete" | "greedy"
        self._depth:    int  = 6
        self._weights:  dict = dict(MOVE_WEIGHTS)   # per-action edge costs
        self._use_dist: bool = True         # include Manhattan dist penalty
        self.game = Game2048(size=self._size, deterministic=True)
        self.best = 0

        # Animations
        self._spawn_pos:   tuple[int, int] | None = None
        self._appear_t0:   float = -1.0
        self._pop_cells:   set[tuple[int, int]] = set()
        self._pop_t0:      float = -1.0

        # Overlays
        self._show_win: bool = False

        # Progress tracking (updated by solver thread, snapshotted every 10 s)
        self._progress:      dict  = {}
        self._progress_snap: dict  = {}
        self._progress_snap_t: float = 0.0

        # ── Header buttons (y = 103, h = 42) ─────────────────────────────
        _hby = 103
        self._btn_2x2 = pygame.Rect(BOARD_X,        _hby, 58, 42)
        self._btn_3x3 = pygame.Rect(BOARD_X + 68,   _hby, 58, 42)
        self._btn_4x4 = pygame.Rect(BOARD_X + 136,  _hby, 58, 42)
        self._btn_new = pygame.Rect(WIN_W - BOARD_X - 144, _hby, 144, 42)

        # ── Footer rows ──────────────────────────────────────────────────
        _fy1  = BOARD_Y + BOARD_AREA + 32  # mode / depth row
        _fy_w = _fy1 + 48                  # weights row
        _fy2  = _fy_w + 48                 # solve button row
        _dr   = WIN_W - BOARD_X            # right edge (686)

        self._btn_complete    = pygame.Rect(BOARD_X,       _fy1, 106, 36)
        self._btn_greedy      = pygame.Rect(BOARD_X + 116, _fy1, 106, 36)
        self._btn_dist        = pygame.Rect(355,            _fy1, 100, 36)
        self._btn_depth_minus = pygame.Rect(_dr - 112,     _fy1,  30, 36)
        self._btn_depth_plus  = pygame.Rect(_dr - 30,      _fy1,  30, 36)

        # Four weight text-input boxes, one per direction.
        # 4 × 168 px slots across the board width; label left of box inside each slot.
        self._weight_boxes: list[tuple[Action, pygame.Rect]] = [
            (act, pygame.Rect(BOARD_X + i * 168 + 74, _fy_w, 68, 32))
            for i, act in enumerate(
                [Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT])
        ]
        self._focused_weight: Action | None = None
        self._weight_editing: str = ""

        self._btn_solve = pygame.Rect((WIN_W - 116) // 2, _fy2, 116, 36)

        # ── Solve / replay state ──────────────────────────────────────────
        self._solving      = False
        self._replay_frames: list[dict] = []
        self._replay_idx   = -1
        self._replay_t0    = 0.0
        self._replay_won   = False

    # ── helpers ───────────────────────────────────────────────────────────

    def _set_icon(self) -> None:
        icon = pygame.Surface((32, 32))
        icon.fill(C_WIN_HEAD)
        pygame.display.set_icon(icon)

    def _font(self, size: int, bold: bool = True) -> pygame.font.Font:
        key = (size, bold)
        if key not in self._fonts:
            self._fonts[key] = pygame.font.SysFont(None, size, bold=bold)
        return self._fonts[key]

    def _cell_rect(self, r: int, c: int) -> pygame.Rect:
        gap, cell, _, off = _tile_layout(self.game.SIZE)
        x = BOARD_X + off + gap + c * (cell + gap)
        y = BOARD_Y + off + gap + r * (cell + gap)
        return pygame.Rect(x, y, cell, cell)

    # ── drawing ───────────────────────────────────────────────────────────

    def _draw_tile(self, value: int, rect: pygame.Rect,
                   scale: float = 1.0) -> None:
        if scale < 0.04:
            return
        if scale != 1.0:
            cx, cy = rect.centerx, rect.centery
            w = max(2, int(rect.w * scale))
            h = max(2, int(rect.h * scale))
            rect = pygame.Rect(cx - w // 2, cy - h // 2, w, h)

        color = TILE_COLORS.get(value, (61, 58, 55)) if value else C_EMPTY
        _rrect(self.screen, color, rect)
        if not value:
            return

        # Scale font proportionally to the cell size (baseline = 106 px for 4×4)
        _, cell, _, _ = _tile_layout(self.game.SIZE)
        factor  = cell / 106.0
        digits  = len(str(value))
        base_fs = 52 if digits <= 2 else (43 if digits == 3 else 33)
        fs      = max(14, int(base_fs * factor))
        tc      = C_TEXT_DK if value <= 4 else C_TEXT_LT
        label   = self._font(fs).render(str(value), True, tc)
        self.screen.blit(label, label.get_rect(center=rect.center))

    def _draw_header(self) -> None:
        # Title
        title = self._font(90).render("2048", True, C_TITLE)
        self.screen.blit(title, (BOARD_X, 8))

        # Subtitle
        win_label = f"(win: {self.game.WIN_TILE})"
        sub_text  = f"Deterministic — 2 always fills the first empty cell  {win_label}"
        sub = self._font(14, bold=False).render(sub_text, True, C_SUB)
        self.screen.blit(sub, (BOARD_X, 90))

        # Score boxes
        for i, (lbl, val) in enumerate([("SCORE", self.game.score),
                                         ("BEST",  self.best)]):
            bx  = WIN_W - BOARD_X - 140 - i * 154
            box = pygame.Rect(bx, 8, 140, 70)
            _rrect(self.screen, C_SCORE_BG, box, 6)
            ls = self._font(14).render(lbl, True, C_SCORE_LBL)
            vs = self._font(28).render(str(val), True, C_SCORE_VAL)
            self.screen.blit(ls, ls.get_rect(centerx=box.centerx, top=box.top + 8))
            self.screen.blit(vs, vs.get_rect(centerx=box.centerx, bottom=box.bottom - 8))

        # Board-size toggle buttons
        for btn, lbl, sz in [(self._btn_2x2, "2×2", 2),
                              (self._btn_3x3, "3×3", 3),
                              (self._btn_4x4, "4×4", 4)]:
            active = (self._size == sz)
            _rrect(self.screen, C_ACTIVE_BG if active else C_BTN_BG, btn, 6)
            s = self._font(20).render(lbl, True,
                                      C_ACTIVE_TX if active else C_BTN_TEXT)
            self.screen.blit(s, s.get_rect(center=btn.center))

        # New Game
        _rrect(self.screen, C_BTN_BG, self._btn_new, 6)
        ns = self._font(21).render("New Game", True, C_BTN_TEXT)
        self.screen.blit(ns, ns.get_rect(center=self._btn_new.center))

    def _tile_scale(self, pos: tuple[int, int], now: float) -> float:
        if pos == self._spawn_pos and self._appear_t0 >= 0:
            elapsed = (now - self._appear_t0) * 1000.0
            if elapsed < APPEAR_MS:
                return _ease_out(elapsed / APPEAR_MS)
            self._appear_t0 = -1.0

        if pos in self._pop_cells and self._pop_t0 >= 0:
            elapsed = (now - self._pop_t0) * 1000.0
            if elapsed < POP_MS:
                return _ease_bell(elapsed / POP_MS)
            self._pop_t0 = -1.0
            self._pop_cells.clear()

        return 1.0

    def _draw_board(self) -> None:
        _, _, px, off = _tile_layout(self.game.SIZE)
        _rrect(self.screen, C_BOARD,
               pygame.Rect(BOARD_X + off, BOARD_Y + off, px, px), 8)

        for r in range(self.game.SIZE):
            for c in range(self.game.SIZE):
                _rrect(self.screen, C_EMPTY, self._cell_rect(r, c), 6)

        now = time.monotonic()
        for r in range(self.game.SIZE):
            for c in range(self.game.SIZE):
                self._draw_tile(self.game.board[r][c],
                                self._cell_rect(r, c),
                                self._tile_scale((r, c), now))

    def _draw_footer(self) -> None:
        hint = self._font(14, bold=False).render(
            "Arrow keys or W A S D   |   N: new game", True, C_HINT)
        self.screen.blit(hint, hint.get_rect(
            centerx=WIN_W // 2,
            top=BOARD_Y + BOARD_AREA + 10))

        # ── Mode toggles ─────────────────────────────────────────────────
        for btn, lbl, mode in [
            (self._btn_complete, "Complete", "complete"),
            (self._btn_greedy,   "Greedy",   "greedy"),
        ]:
            active = (self._mode == mode)
            _rrect(self.screen, C_ACTIVE_BG if active else C_BTN_BG, btn, 6)
            s = self._font(18).render(lbl, True,
                                      C_ACTIVE_TX if active else C_BTN_TEXT)
            self.screen.blit(s, s.get_rect(center=btn.center))

        # ── Dist toggle ───────────────────────────────────────────────────
        dist_bg  = C_ACTIVE_BG if self._use_dist else C_BTN_BG
        dist_tx  = C_ACTIVE_TX if self._use_dist else C_BTN_TEXT
        dist_lbl = "Dist: ON" if self._use_dist else "Dist: OFF"
        _rrect(self.screen, dist_bg, self._btn_dist, 6)
        ds = self._font(17).render(dist_lbl, True, dist_tx)
        self.screen.blit(ds, ds.get_rect(center=self._btn_dist.center))

        # ── Depth controls ───────────────────────────────────────────────
        cy = self._btn_complete.centery

        lbl_s = self._font(16, bold=False).render("Depth:", True, C_HINT)
        self.screen.blit(lbl_s, lbl_s.get_rect(
            right=self._btn_depth_minus.left - 8, centery=cy))

        _rrect(self.screen, C_BTN_BG, self._btn_depth_minus, 6)
        ms = self._font(22).render("−", True, C_BTN_TEXT)
        self.screen.blit(ms, ms.get_rect(center=self._btn_depth_minus.center))

        num_cx = (self._btn_depth_minus.right + self._btn_depth_plus.left) // 2
        ds = self._font(20).render(str(self._depth), True, C_TITLE)
        self.screen.blit(ds, ds.get_rect(centerx=num_cx, centery=cy))

        _rrect(self.screen, C_BTN_BG, self._btn_depth_plus, 6)
        ps = self._font(22).render("+", True, C_BTN_TEXT)
        self.screen.blit(ps, ps.get_rect(center=self._btn_depth_plus.center))

        # ── Weight text inputs (Complete mode; dimmed in Greedy) ────────
        _w_names = {Action.UP: "UP", Action.DOWN: "DOWN",
                    Action.LEFT: "LEFT", Action.RIGHT: "RIGHT"}
        dim = self._mode != "complete"
        fg  = C_HINT if dim else C_TITLE

        for act, box in self._weight_boxes:
            focused = (self._focused_weight == act)
            lbl = self._font(15, bold=False).render(_w_names[act], True, fg)
            self.screen.blit(lbl, lbl.get_rect(right=box.left - 6,
                                                centery=box.centery))
            box_bg = (255, 252, 240) if focused else (238, 228, 218)
            pygame.draw.rect(self.screen, box_bg, box, border_radius=4)
            border = C_ACTIVE_BG if focused else (C_BTN_BG if not dim else (170, 160, 150))
            pygame.draw.rect(self.screen, border, box, 2, border_radius=4)
            text = self._weight_editing if focused else str(self._weights[act])
            ts = self._font(17).render(text, True, C_TEXT_DK if not dim else C_HINT)
            self.screen.blit(ts, ts.get_rect(center=box.center))

        # ── Solve button ─────────────────────────────────────────────────
        if self._solving:
            solve_bg, solve_lbl = C_SOLVER_ON, "Solving…"
        elif self._replay_idx >= 0:
            solve_bg, solve_lbl = C_SOLVER_ON, "Playing…"
        else:
            solve_bg, solve_lbl = C_BTN_BG, "Solve"
        _rrect(self.screen, solve_bg, self._btn_solve, 6)
        svs = self._font(19).render(solve_lbl, True, C_BTN_TEXT)
        self.screen.blit(svs, svs.get_rect(center=self._btn_solve.center))

    def _draw_overlay(self, heading: str, sub: str,
                      head_color: tuple[int, int, int]) -> None:
        _, _, px, off = _tile_layout(self.game.SIZE)
        veil = pygame.Surface((px, px), pygame.SRCALPHA)
        veil.fill((238, 228, 218, 185))
        self.screen.blit(veil, (BOARD_X + off, BOARD_Y + off))

        cx = BOARD_X + off + px // 2
        cy = BOARD_Y + off + px // 2
        hs = self._font(70).render(heading, True, head_color)
        ss = self._font(17, bold=False).render(sub, True, C_SUB)
        self.screen.blit(hs, hs.get_rect(centerx=cx, centery=cy - 30))
        self.screen.blit(ss, ss.get_rect(centerx=cx, centery=cy + 42))

    def _progress_sub(self) -> str:
        p = self._progress_snap
        if not p or p.get("status") == "starting":
            label = "Complete IDA*" if self._mode == "complete" else f"Greedy (depth {self._depth})"
            return f"{label}  —  starting…"
        if p.get("type") == "complete":
            return (f"Complete IDA*  |  best tile {p.get('best_tile', 0)}"
                    f"  |  best h {p['best_h']:.1f}"
                    f"  |  threshold {p['threshold']:.1f}"
                    f"  |  iter {p['iterations']}")
        return (f"Greedy (depth {p['depth']})  |  best tile {p['best_tile']}"
                f"  |  step {p['step']}  |  h {p['h']:.1f}")

    def _render(self) -> None:
        self.screen.fill(C_BG)
        self._draw_header()
        self._draw_board()
        self._draw_footer()

        if self._solving:
            now = time.monotonic()
            if now - self._progress_snap_t >= 10.0 and self._progress:
                self._progress_snap   = dict(self._progress)
                self._progress_snap_t = now
            self._draw_overlay("Solving…", self._progress_sub(), C_TITLE)
        elif self.game.game_over:
            self._draw_overlay("Game Over!", "Press N to start again", C_TITLE)
        elif self._show_win:
            self._draw_overlay("You Win!", "Keep going or press N", C_WIN_HEAD)

        pygame.display.flip()

    # ── game logic ────────────────────────────────────────────────────────

    def _apply(self, action: Action) -> None:
        if self.game.game_over:
            return
        was_won   = self.game.won
        old_board = [row[:] for row in self.game.board]
        changed   = self.game.step(action)
        if not changed:
            return

        self.best = max(self.best, self.game.score)
        if not was_won and self.game.won:
            self._show_win = True
        elif was_won:
            self._show_win = False

        now = time.monotonic()
        if self.game.last_spawn is not None:
            self._spawn_pos = self.game.last_spawn
            self._appear_t0 = now

        self._pop_cells = {
            (r, c)
            for r in range(self.game.SIZE) for c in range(self.game.SIZE)
            if old_board[r][c] > 0
            and self.game.board[r][c] == old_board[r][c] * 2
        }
        if self._pop_cells:
            self._pop_t0 = now

    def _new_game(self, size: int | None = None) -> None:
        if size is not None:
            self._size = size
        self.game        = Game2048(size=self._size, deterministic=True)
        self._appear_t0  = -1.0
        self._pop_t0     = -1.0
        self._pop_cells  = set()
        self._show_win        = False
        self._focused_weight  = None
        self._weight_editing  = ""
        self._solving         = False
        self._replay_frames = []
        self._replay_idx   = -1

    def _commit_weight(self) -> None:
        if self._focused_weight is None or not self._weight_editing:
            return
        try:
            self._weights[self._focused_weight] = max(1, min(9999, int(self._weight_editing)))
        except ValueError:
            pass
        self._weight_editing = ""

    def _start_solve(self) -> None:
        """Begin a full-game solve in a background thread."""
        if self._solving:
            return
        self._new_game()          # fresh board; also resets replay/solve state
        self._progress      = {}
        self._progress_snap = {"type": self._mode, "status": "starting"}
        self._progress_snap_t = time.monotonic()
        self._solving    = True
        t = threading.Thread(target=self._run_solve, daemon=True)
        t.start()

    def _run_solve(self) -> None:
        """Background thread: solve the game, then hand off frames to replay."""
        h_fn = merge_chain_deficit_dist if self._use_dist else merge_chain_deficit
        if self._mode == "complete":
            won, frames = solve_det(self.game.clone(), h_fn,
                                    progress=self._progress,
                                    weights=self._weights)
        else:
            won, frames = solve_greedy_h(self.game.clone(), h_fn,
                                         depth=self._depth, progress=self._progress)
        # Write results before clearing the _solving flag so the main loop
        # never sees _solving=False with empty frames.
        self._replay_frames = frames
        self._replay_won    = won
        self._replay_idx    = 0
        self._replay_t0     = time.monotonic()
        self._solving       = False   # signal main loop

    def _advance_replay(self) -> None:
        """Step one frame forward in the solve replay."""
        if self._replay_idx < 0 or not self._replay_frames:
            return
        if self._replay_idx >= len(self._replay_frames):
            # Replay finished — leave board in final state
            final = self._replay_frames[-1]
            self.game.won       = final["won"]
            self.game.game_over = final["game_over"]
            if self._replay_won:
                self._show_win = True
            self._replay_idx = -1
            return

        fr = self._replay_frames[self._replay_idx]
        self.game.board     = [list(row) for row in fr["board"]]
        self.game.score     = fr["score"]
        self.game.won       = fr["won"]
        self.game.game_over = fr["game_over"]
        self.best           = max(self.best, fr["score"])

        # Minimal spawn animation during replay
        self._spawn_pos = fr["spawn"]
        if fr["spawn"] is not None:
            self._appear_t0 = time.monotonic()

        self._replay_idx += 1

    # ── event loop ────────────────────────────────────────────────────────

    def run(self) -> None:
        KEY_MAP = {
            pygame.K_LEFT:  Action.LEFT,  pygame.K_a: Action.LEFT,
            pygame.K_RIGHT: Action.RIGHT, pygame.K_d: Action.RIGHT,
            pygame.K_UP:    Action.UP,    pygame.K_w: Action.UP,
            pygame.K_DOWN:  Action.DOWN,  pygame.K_s: Action.DOWN,
        }

        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
                elif event.type == pygame.KEYDOWN:
                    if self._focused_weight is not None:
                        k = event.key
                        if k in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_TAB):
                            self._commit_weight()
                            self._focused_weight = None
                        elif k == pygame.K_ESCAPE:
                            self._focused_weight = None
                            self._weight_editing = ""
                        elif k == pygame.K_BACKSPACE:
                            self._weight_editing = self._weight_editing[:-1]
                        elif event.unicode.isdigit() and len(self._weight_editing) < 4:
                            self._weight_editing += event.unicode
                    else:
                        if event.key in (pygame.K_n, pygame.K_r):
                            self._new_game()
                        elif event.key == pygame.K_ESCAPE:
                            pygame.quit()
                            sys.exit()
                        elif event.key in KEY_MAP:
                            self._apply(KEY_MAP[event.key])
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    p = event.pos
                    busy = self._solving or self._replay_idx >= 0
                    # Weight boxes: focus on click, commit+unfocus on click elsewhere
                    weight_hit = False
                    for act, box in self._weight_boxes:
                        if box.collidepoint(p):
                            self._commit_weight()
                            self._focused_weight = act
                            self._weight_editing = str(self._weights[act])
                            weight_hit = True
                            break
                    if not weight_hit and self._focused_weight is not None:
                        self._commit_weight()
                        self._focused_weight = None
                    if   self._btn_new.collidepoint(p):      self._new_game()
                    elif self._btn_2x2.collidepoint(p):      self._new_game(size=2)
                    elif self._btn_3x3.collidepoint(p):      self._new_game(size=3)
                    elif self._btn_4x4.collidepoint(p):      self._new_game(size=4)
                    elif self._btn_complete.collidepoint(p): self._mode = "complete"
                    elif self._btn_greedy.collidepoint(p):   self._mode = "greedy"
                    elif self._btn_dist.collidepoint(p):     self._use_dist = not self._use_dist
                    elif self._btn_depth_minus.collidepoint(p):
                        self._depth = max(1, self._depth - 1)
                    elif self._btn_depth_plus.collidepoint(p):
                        self._depth = min(20, self._depth + 1)
                    elif self._btn_solve.collidepoint(p):
                        self._start_solve()

            # Replay tick
            if self._replay_idx >= 0:
                now = time.monotonic()
                if now - self._replay_t0 >= REPLAY_DELAY:
                    self._advance_replay()
                    self._replay_t0 = now

            self._render()
            self.clock.tick(FPS)


def main() -> None:
    GUI().run()


if __name__ == "__main__":
    main()
