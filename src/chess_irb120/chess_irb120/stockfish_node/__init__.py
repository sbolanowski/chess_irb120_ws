"""Subpackage for Node 4 (`stockfish_node`): Stockfish UCI bridge, board state, and ROS 2 node."""

from chess_irb120.stockfish_node.board_state import (
    MoveExecutionResult,
    apply_uci_move,
    normalize_color,
    parse_board_state_payload,
)
from chess_irb120.stockfish_node.engine import StockfishEngine, resolve_stockfish_binary

__all__ = [
    'MoveExecutionResult',
    'StockfishEngine',
    'apply_uci_move',
    'normalize_color',
    'parse_board_state_payload',
    'resolve_stockfish_binary',
]
