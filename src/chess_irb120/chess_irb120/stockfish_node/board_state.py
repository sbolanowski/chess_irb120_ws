"""
Basic board state management and UCI move execution (`stockfish_node/board_state.py`).

Supports:
1. Interpreting board state and active turn (`white` / `black`) from FEN,
   a square dictionary (`{'e4': 'P', ...}`), or an 8x8 matrix.
2. Identifying which piece occupies the origin square, its target square, and whether it captures.
3. Executing the UCI move (including captures, castling, en passant, and promotion)
   and returning the updated board state as both FEN and a square map.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from chess_irb120.common.board_utils import (
    FILES,
    PIECE_NAMES,
    RANKS,
    fen_to_piece_map,
    format_ascii_board,
    piece_map_to_fen,
    sanitize_fen,
)


@dataclass(frozen=True)
class MoveExecutionResult:
    """Complete result after computing and executing a move on the board."""

    uci_move: str
    from_square: str
    to_square: str
    piece_symbol: str               # FEN symbol ('p', 'n', 'P', 'K', ...)
    piece_type: str                 # Uppercase piece type ('P', 'N', 'B', 'R', 'Q', 'K')
    piece_color: str                # 'white' or 'black'
    piece_name: str                 # E.g. 'Black Pawn', 'Black Knight'
    is_capture: bool
    captured_piece: Optional[str]
    captured_piece_name: Optional[str]
    promotion: Optional[str]
    is_castling: bool
    fen_before: str
    fen_after: str
    turn_before: str                # 'white' or 'black'
    turn_after: str                 # 'white' or 'black'
    board_state: Dict[str, str]     # Updated map {'a8': 'r', ...}
    ascii_board: str
    captured_square: Optional[str] = None  # Square where the captured piece stood (e.g. 'd5' or en passant 'd5')


def normalize_color(value: str) -> str:
    """Normalize `'w'`/`'white'` -> `'white'` and `'b'`/`'black'` -> `'black'`."""
    clean = value.strip().lower()
    if clean in {'w', 'white'}:
        return 'white'
    if clean in {'b', 'black'}:
        return 'black'
    raise ValueError(f"Invalid color/turn: '{value}'. Use 'white' or 'black'.")


def parse_board_state_payload(payload: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """
    Extract `(fen, turn_color)` from a dictionary received on `/chess/board_state`.
    Returns `None` if the message is only a passthrough ping without board state.
    """
    has_state = any(k in payload for k in ('fen', 'board_state', 'squares', 'grid'))
    if not has_state:
        return None

    explicit_turn: Optional[str] = None
    if 'turn' in payload and payload['turn'] is not None:
        explicit_turn = normalize_color(str(payload['turn']))
    elif 'active_color' in payload and payload['active_color'] is not None:
        explicit_turn = normalize_color(str(payload['active_color']))

    if 'fen' in payload and payload['fen']:
        raw_fen = str(payload['fen']).strip()
        parts = raw_fen.split()
        if len(parts) == 1:
            turn_char = 'w' if (explicit_turn or 'white') == 'white' else 'b'
            fen = f'{parts[0]} {turn_char} KQkq - 0 1'
        else:
            if explicit_turn is not None:
                parts[1] = 'w' if explicit_turn == 'white' else 'b'
            while len(parts) < 6:
                defaults = ['w', 'KQkq', '-', '0', '1']
                parts.append(defaults[len(parts) - 1])
            fen = ' '.join(parts[:6])

        fen = sanitize_fen(fen)
        turn_color = normalize_color(fen.split()[1])
        return fen, turn_color

    pieces_map: Dict[str, str] = {}
    if isinstance(payload.get('board_state'), dict):
        for sq, val in payload['board_state'].items():
            if isinstance(val, str) and len(val) == 1 and val.isalpha():
                pieces_map[sq.lower()] = val
            elif isinstance(val, dict) and val.get('fen_symbol'):
                pieces_map[sq.lower()] = str(val['fen_symbol'])
    elif isinstance(payload.get('squares'), dict):
        for sq, val in payload['squares'].items():
            if isinstance(val, dict) and val.get('fen_symbol'):
                pieces_map[sq.lower()] = str(val['fen_symbol'])
            elif isinstance(val, str) and len(val) == 1 and val.isalpha():
                pieces_map[sq.lower()] = val
    elif isinstance(payload.get('grid'), list):
        grid = payload['grid']
        for r_idx, row in enumerate(grid[:8]):
            for c_idx, cell in enumerate(row[:8]):
                if isinstance(cell, str) and len(cell) == 1 and cell.isalpha():
                    sq = f'{FILES[c_idx]}{8 - r_idx}'
                    pieces_map[sq] = cell

    turn_color = explicit_turn or 'white'
    turn_char = 'w' if turn_color == 'white' else 'b'
    fen = piece_map_to_fen(pieces_map, active_color=turn_char)
    return fen, turn_color


def _update_castling_rights(
    castling: str,
    moving_piece: str,
    from_sq: str,
    to_sq: str,
) -> str:
    if castling == '-':
        return '-'
    rights = set(castling)
    if moving_piece == 'K':
        rights.discard('K')
        rights.discard('Q')
    elif moving_piece == 'k':
        rights.discard('k')
        rights.discard('q')

    for sq, flag in (('h1', 'K'), ('a1', 'Q'), ('h8', 'k'), ('a8', 'q')):
        if from_sq == sq or to_sq == sq:
            rights.discard(flag)

    ordered = ''.join(ch for ch in 'KQkq' if ch in rights)
    return ordered if ordered else '-'


def apply_uci_move(fen: str, uci_move: str) -> MoveExecutionResult:
    """
    Execute a UCI move (`'e7e5'`, `'g8f6'`, `'e8g8'`, `'e7e8q'`, etc.) on `fen`,
    identifying the origin piece and target square and generating the new board state.
    """
    clean_uci = uci_move.strip().lower()
    if len(clean_uci) not in (4, 5):
        raise ValueError(f"Invalid UCI format: '{uci_move}'")

    from_sq = clean_uci[:2]
    to_sq = clean_uci[2:4]
    promo_char = clean_uci[4] if len(clean_uci) == 5 else None

    if from_sq[0] not in FILES or from_sq[1] not in RANKS or to_sq[0] not in FILES or to_sq[1] not in RANKS:
        raise ValueError(f"Squares out of range in UCI move: '{uci_move}'")

    parts = fen.strip().split()
    active_char = parts[1] if len(parts) > 1 else 'w'
    castling = parts[2] if len(parts) > 2 else '-'
    en_passant = parts[3] if len(parts) > 3 else '-'
    halfmove = int(parts[4]) if len(parts) > 4 and parts[4].isdigit() else 0
    fullmove = int(parts[5]) if len(parts) > 5 and parts[5].isdigit() else 1

    turn_before = normalize_color(active_char)
    pieces = fen_to_piece_map(fen)

    if from_sq not in pieces:
        raise ValueError(f"No piece on origin square '{from_sq}' for FEN: {fen}")

    moving_piece = pieces.pop(from_sq)
    piece_color = 'white' if moving_piece.isupper() else 'black'
    if piece_color != turn_before:
        raise ValueError(
            f"Piece '{moving_piece}' on {from_sq} ({piece_color}) does not match active turn ({turn_before})."
        )

    captured_piece = pieces.get(to_sq)
    captured_square = to_sq if captured_piece is not None else None
    is_en_passant = (
        moving_piece.upper() == 'P'
        and to_sq == en_passant
        and from_sq[0] != to_sq[0]
        and captured_piece is None
    )
    if is_en_passant:
        ep_captured_sq = f'{to_sq[0]}{from_sq[1]}'
        captured_piece = pieces.pop(ep_captured_sq, None)
        if captured_piece is not None:
            captured_square = ep_captured_sq

    is_castling = moving_piece.upper() == 'K' and abs(FILES.index(to_sq[0]) - FILES.index(from_sq[0])) == 2
    if is_castling:
        if to_sq == 'g1':
            rook = pieces.pop('h1', 'R')
            pieces['f1'] = rook
        elif to_sq == 'c1':
            rook = pieces.pop('a1', 'R')
            pieces['d1'] = rook
        elif to_sq == 'g8':
            rook = pieces.pop('h8', 'r')
            pieces['f8'] = rook
        elif to_sq == 'c8':
            rook = pieces.pop('a8', 'r')
            pieces['d8'] = rook

    final_piece = moving_piece
    if promo_char is not None and moving_piece.upper() == 'P':
        final_piece = promo_char.upper() if piece_color == 'white' else promo_char.lower()

    pieces[to_sq] = final_piece

    new_en_passant = '-'
    if moving_piece.upper() == 'P' and abs(int(to_sq[1]) - int(from_sq[1])) == 2:
        mid_rank = (int(from_sq[1]) + int(to_sq[1])) // 2
        new_en_passant = f'{from_sq[0]}{mid_rank}'

    new_castling = _update_castling_rights(castling, moving_piece, from_sq, to_sq)
    is_capture = captured_piece is not None
    new_halfmove = 0 if (moving_piece.upper() == 'P' or is_capture) else (halfmove + 1)
    next_char = 'b' if active_char == 'w' else 'w'
    turn_after = normalize_color(next_char)
    new_fullmove = fullmove + (1 if active_char == 'b' else 0)

    fen_after = piece_map_to_fen(
        pieces=pieces,
        active_color=next_char,
        castling=new_castling,
        en_passant=new_en_passant,
        halfmove=new_halfmove,
        fullmove=new_fullmove,
    )

    return MoveExecutionResult(
        uci_move=clean_uci,
        from_square=from_sq,
        to_square=to_sq,
        piece_symbol=moving_piece,
        piece_type=moving_piece.upper(),
        piece_color=piece_color,
        piece_name=PIECE_NAMES.get(moving_piece, moving_piece),
        is_capture=is_capture,
        captured_piece=captured_piece,
        captured_piece_name=PIECE_NAMES.get(captured_piece) if captured_piece else None,
        promotion=promo_char,
        is_castling=is_castling,
        fen_before=fen,
        fen_after=fen_after,
        turn_before=turn_before,
        turn_after=turn_after,
        board_state=dict(pieces),
        ascii_board=format_ascii_board(pieces),
        captured_square=captured_square,
    )


def resolve_raw_coordinates(
    piece_or_square_data: Dict[str, Any],
    square_name: Optional[str] = None,
    square_centers_raw: Optional[Dict[str, Any]] = None,
    board_to_image: Optional[np.ndarray] = None,
    square_size_px: float = 100.0,
) -> Optional[List[float]]:
    """
    Resolve raw pixel coordinates (u, v) in the ORIGINAL webcam image.
    Essential so TableCalibrator operates in full camera perspective.

    Resolution priority:
    1. 'base_center_raw_px': Piece base in the original image on the Z=0 plane (3D parallax compensated).
    2. 'center_raw_px': ArUco marker center projected to the original image.
    3. 'square_center_raw_px': Square center in the original image.
    4. square_centers_raw.get(square_name): Original-image center from the global 8x8 map.
    5. Projection of 'base_center_px' or 'center_px' (rectified 800x800) to the original image via 'board_to_image'.
    6. Projection of the square center [col+0.5, row+0.5] to the original image via 'board_to_image'.
    """
    sq_raw = square_centers_raw or {}

    # 1. Direct coordinates in original image (prioritizing base at Z=0 to avoid X/Y parallax error)
    for key in ('base_center_raw_px', 'center_raw_px', 'square_center_raw_px'):
        val = piece_or_square_data.get(key)
        if val is not None and isinstance(val, (list, tuple)) and len(val) >= 2:
            return [round(float(val[0]), 2), round(float(val[1]), 2)]

    # 2. Square lookup in global original-image coordinates map
    if square_name and square_name in sq_raw:
        val = sq_raw[square_name]
        if val is not None and isinstance(val, (list, tuple)) and len(val) >= 2:
            return [round(float(val[0]), 2), round(float(val[1]), 2)]

    # 3. Analytical projection when board_to_image matrix (H_board_to_image) is available
    if board_to_image is not None:
        c_px = piece_or_square_data.get('base_center_px') or piece_or_square_data.get('center_px')
        if c_px is not None and isinstance(c_px, (list, tuple)) and len(c_px) >= 2:
            try:
                pt_h = np.array([c_px[0] / square_size_px, c_px[1] / square_size_px, 1.0], dtype=float)
                mapped = board_to_image @ pt_h
                if abs(mapped[2]) > 1e-9:
                    return [round(float(mapped[0] / mapped[2]), 2), round(float(mapped[1] / mapped[2]), 2)]
            except Exception:
                pass

        if square_name and len(square_name) >= 2:
            try:
                c_idx = 'abcdefgh'.index(square_name[0].lower())
                r_idx = 8 - int(square_name[1])
                pt_h = np.array([c_idx + 0.5, r_idx + 0.5, 1.0], dtype=float)
                mapped = board_to_image @ pt_h
                if abs(mapped[2]) > 1e-9:
                    return [round(float(mapped[0] / mapped[2]), 2), round(float(mapped[1] / mapped[2]), 2)]
            except Exception:
                pass

    # 4. Backward-compatible fallback (e.g., purely synthetic mock tests without a camera image)
    c_px = piece_or_square_data.get('center_px')
    if c_px is not None and isinstance(c_px, (list, tuple)) and len(c_px) >= 2:
        return [round(float(c_px[0]), 2), round(float(c_px[1]), 2)]

    return None
