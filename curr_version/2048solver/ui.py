from __future__ import annotations
import curses
import locale
from game import Game2048, Action

# ── Layout constants ──────────────────────────────────────────────────────
_IW = 7                          # interior cell width  (chars)
_IH = 3                          # interior cell height (rows: pad + value + pad)
_S  = Game2048.SIZE              # 4
_ST = _IW + 1                    # cell stride = 8

GRID_W: int = _S * _ST + 1      # 33 columns  (4×8 + 1 right border)
GRID_H: int = _S * (_IH + 1) + 1  # 17 rows  (4×4 + 1 bottom border)

_MIN_COLS = GRID_W
_MIN_ROWS = 22   # 2 header + 1 blank + 17 grid + 1 blank + 1 footer

# ── Colour pairs: value → (pair_id, bold) ────────────────────────────────
_TILE_STYLE: dict[int, tuple[int, bool]] = {
    0:    (1, False),   # empty – default terminal bg
    2:    (2, False),   # warm yellow
    4:    (2, True),
    8:    (3, False),   # red
    16:   (3, True),
    32:   (4, False),   # magenta
    64:   (4, True),
    128:  (5, False),   # green
    256:  (5, True),
    512:  (6, False),   # cyan
    1024: (6, True),
    2048: (7, False),   # blue – the crown jewel
}
_FALLBACK_STYLE = (7, True)      # anything beyond 2048


def _tile_attr(value: int) -> int:
    pair_id, bold = _TILE_STYLE.get(value, _FALLBACK_STYLE)
    attr = curses.color_pair(pair_id)
    return attr | curses.A_BOLD if bold else attr


def _setup_colors() -> None:
    curses.start_color()
    curses.use_default_colors()                                       # -1 = transparent bg
    curses.init_pair(1, curses.COLOR_WHITE,   -1)                    # empty
    curses.init_pair(2, curses.COLOR_BLACK,   curses.COLOR_YELLOW)   # 2 / 4
    curses.init_pair(3, curses.COLOR_WHITE,   curses.COLOR_RED)      # 8 / 16
    curses.init_pair(4, curses.COLOR_WHITE,   curses.COLOR_MAGENTA)  # 32 / 64
    curses.init_pair(5, curses.COLOR_BLACK,   curses.COLOR_GREEN)    # 128 / 256
    curses.init_pair(6, curses.COLOR_BLACK,   curses.COLOR_CYAN)     # 512 / 1024
    curses.init_pair(7, curses.COLOR_WHITE,   curses.COLOR_BLUE)     # 2048+


def _draw_grid(scr: curses.window, game: Game2048, gy: int, gx: int) -> None:
    # ── horizontal rules ────────────────────────────────────────────────
    for row in range(_S + 1):
        y = gy + row * (_IH + 1)
        if   row == 0: l, m, r = "┌", "┬", "┐"
        elif row == _S: l, m, r = "└", "┴", "┘"
        else:           l, m, r = "├", "┼", "┤"
        line = l + (("─" * _IW) + m) * (_S - 1) + ("─" * _IW) + r
        scr.addstr(y, gx, line)

    # ── vertical borders ────────────────────────────────────────────────
    for r in range(_S):
        for pad in range(_IH):
            y = gy + r * (_IH + 1) + 1 + pad
            for col in range(_S + 1):
                scr.addstr(y, gx + col * _ST, "│")

    # ── tile backgrounds and values ──────────────────────────────────────
    for r in range(_S):
        for c in range(_S):
            val  = game.board[r][c]
            attr = _tile_attr(val)
            cy   = gy + r * (_IH + 1) + 1   # top interior row of this cell
            cx   = gx + c * _ST + 1          # left interior col

            for dy in range(_IH):
                scr.addstr(cy + dy, cx, " " * _IW, attr)

            if val:
                scr.addstr(cy + _IH // 2, cx,
                           str(val).center(_IW), attr | curses.A_BOLD)


def run(scr: curses.window) -> None:
    curses.curs_set(0)
    _setup_colors()
    scr.keypad(True)

    game = Game2048()
    best = 0

    while True:
        best = max(best, game.score)
        rows, cols = scr.getmaxyx()
        scr.erase()

        # Horizontally center the board
        gx = max(0, (cols - GRID_W) // 2)
        gy = 3

        # ── terminal-too-small guard ─────────────────────────────────────
        if rows < _MIN_ROWS or cols < _MIN_COLS:
            scr.addstr(0, 0, f"Resize terminal to ≥{_MIN_COLS}×{_MIN_ROWS}"[:cols])
            scr.refresh()
            if scr.getch() in (ord("q"), ord("Q")):
                return
            continue

        try:
            # ── title ────────────────────────────────────────────────────
            title = "2 0 4 8"
            scr.addstr(1, max(0, (cols - len(title)) // 2),
                       title, curses.A_BOLD | curses.color_pair(7))

            # ── scores ───────────────────────────────────────────────────
            score_s = f"Score: {game.score}"
            best_s  = f"Best: {best}"
            scr.addstr(2, gx, score_s)
            scr.addstr(2, gx + GRID_W - len(best_s), best_s)

            # ── board ────────────────────────────────────────────────────
            _draw_grid(scr, game, gy, gx)

            # ── help bar ─────────────────────────────────────────────────
            hints = "W/↑  A/←  S/↓  D/→    R: new game    Q: quit"
            scr.addstr(gy + GRID_H + 1,
                       max(0, (cols - len(hints)) // 2), hints)

            # ── overlays ─────────────────────────────────────────────────
            # Use the value row of board-row 1 (gy+6) as overlay anchor —
            # gy+8 would land on a horizontal rule.
            msg_y = gy + 6
            if game.game_over:
                msg = " GAME OVER!  Press R to restart "
                scr.addstr(msg_y, gx + max(0, (GRID_W - len(msg)) // 2),
                           msg, curses.A_REVERSE | curses.A_BOLD)
            elif game.won:
                msg = " YOU WIN!  Keep going or press R "
                scr.addstr(msg_y, gx + max(0, (GRID_W - len(msg)) // 2),
                           msg, curses.color_pair(7) | curses.A_BOLD)

        except curses.error:
            pass   # guard against last-cell write or tiny resize races

        scr.refresh()

        # ── input ────────────────────────────────────────────────────────
        key = scr.getch()
        if key in (ord("q"), ord("Q")):
            return
        elif key in (ord("r"), ord("R")):
            game = Game2048()
        elif key in (ord("w"), ord("W"), curses.KEY_UP):
            game.step(Action.UP)
        elif key in (ord("s"), ord("S"), curses.KEY_DOWN):
            game.step(Action.DOWN)
        elif key in (ord("a"), ord("A"), curses.KEY_LEFT):
            game.step(Action.LEFT)
        elif key in (ord("d"), ord("D"), curses.KEY_RIGHT):
            game.step(Action.RIGHT)


def main() -> None:
    locale.setlocale(locale.LC_ALL, "")
    try:
        curses.wrapper(run)
    except KeyboardInterrupt:
        pass
