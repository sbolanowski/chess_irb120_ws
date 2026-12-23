"""
ANSI color and formatting utilities for console output and ROS 2 logs.

Provides emoji-free semantic badges and visual differentiation using standard
ANSI escape sequences compatible with light and dark terminal themes. Respects
the `NO_COLOR` environment variable when plain text output is desired.
"""

import os
from typing import Dict, Optional

from chess_irb120.common.board_utils import FILES, RANKS

USE_COLOR: bool = os.environ.get('NO_COLOR') is None

if USE_COLOR:
    os.environ.setdefault('RCUTILS_COLORIZED_OUTPUT', '1')

RESET = '\033[0m'
BOLD = '\033[1m'
DIM = '\033[2m'

RED = '\033[31m'
GREEN = '\033[32m'
YELLOW = '\033[33m'
BLUE = '\033[34m'
MAGENTA = '\033[35m'
CYAN = '\033[36m'


def style(text: str, *codes: str) -> str:
    """Apply ANSI escape codes to text if color output is enabled."""
    if not USE_COLOR or not codes:
        return str(text)
    return f"{''.join(codes)}{text}{RESET}"


def node_tag(name: str) -> str:
    """Node identification tag: `[node_name]` in bold cyan."""
    return style(f'[{name}]', BOLD, CYAN)


def badge_ok(label: str = 'OK') -> str:
    return style(f'[{label}]', BOLD, GREEN)


def badge_warn(label: str = 'WARN') -> str:
    return style(f'[{label}]', BOLD, YELLOW)


def badge_error(label: str = 'ERROR') -> str:
    return style(f'[{label}]', BOLD, RED)


def badge_info(label: str = 'INFO') -> str:
    return style(f'[{label}]', BOLD, BLUE)


def badge_wait(label: str = 'WAIT') -> str:
    return style(f'[{label}]', BOLD, YELLOW)


def badge_action(label: str = 'ACTION') -> str:
    return style(f'[{label}]', BOLD, YELLOW)


def badge_turn(label: str = 'TURN') -> str:
    return style(f'[{label}]', BOLD, MAGENTA)


def text_ok(text: str) -> str:
    return style(text, BOLD, GREEN)


def text_warn(text: str) -> str:
    return style(text, BOLD, YELLOW)


def text_error(text: str) -> str:
    return style(text, BOLD, RED)


def hl_topic(topic: str) -> str:
    return style(topic, CYAN)


def hl_square(square: str) -> str:
    return style(square, BOLD, YELLOW)


def hl_move(uci_move: str) -> str:
    return style(uci_move, BOLD, GREEN)


def hl_value(value: object) -> str:
    return style(str(value), BOLD)


def hl_side(color_name: str) -> str:
    """Visually distinguish `WHITE` (cyan) from `BLACK` (magenta)."""
    norm = str(color_name).strip().upper()
    if norm in {'WHITE', 'W'}:
        return style(norm, BOLD, CYAN)
    if norm in {'BLACK', 'B'}:
        return style(norm, BOLD, MAGENTA)
    return style(norm, BOLD)


def kv_line(label: str, value: str, width: int = 18) -> str:
    """Format an aligned key-value line for console headers and summaries."""
    key_str = style(f'  - {label:<{width}}:', DIM)
    return f'{key_str} {value}'


def separator(char: str = '=', length: int = 72) -> str:
    return style(char * length, DIM)


def format_colored_board(
    pieces: Dict[str, str],
    from_sq: Optional[str] = None,
    to_sq: Optional[str] = None,
) -> str:
    """
    Render the 8x8 board in the console with color differentiation:
    - White pieces (`P..K`) in bold cyan.
    - Black pieces (`p..k`) in bold magenta.
    - Recent origin square (`from_sq`) in yellow and destination square (`to_sq`) in bold green.
    """
    header = style('    a b c d e f g h', DIM)
    border = style('  +-----------------+', DIM)
    lines = [header, border]

    for rank in reversed(RANKS):
        cells = []
        for file_char in FILES:
            sq = f'{file_char}{rank}'
            piece = pieces.get(sq)
            if piece is None:
                if sq == from_sq:
                    cells.append(style('.', BOLD, YELLOW))
                else:
                    cells.append(style('.', DIM))
            elif sq == to_sq:
                cells.append(style(piece, BOLD, GREEN))
            elif piece.isupper():
                cells.append(style(piece, BOLD, CYAN))
            else:
                cells.append(style(piece, BOLD, MAGENTA))

        rank_lbl = style(rank, DIM)
        pipe = style('|', DIM)
        lines.append(f'{rank_lbl} {pipe} ' + ' '.join(cells) + f' {pipe} {rank_lbl}')

    lines.append(border)
    lines.append(header)
    return '\n'.join(lines)
