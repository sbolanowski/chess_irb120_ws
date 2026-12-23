"""
Helper functions for manipulating and visualizing the internal board representation
(basic conversion between FEN notation and square map, move application,
and ASCII console rendering).
"""

from typing import Dict

FILES = 'abcdefgh'
RANKS = '12345678'

PIECE_NAMES: Dict[str, str] = {
    'P': 'White Pawn',
    'N': 'White Knight',
    'B': 'White Bishop',
    'R': 'White Rook',
    'Q': 'White Queen',
    'K': 'White King',
    'p': 'Black Pawn',
    'n': 'Black Knight',
    'b': 'Black Bishop',
    'r': 'Black Rook',
    'q': 'Black Queen',
    'k': 'Black King',
}


def fen_to_piece_map(fen: str) -> Dict[str, str]:
    """Convert the piece placement field of a FEN string into a dict {'e2': 'P', ...}."""
    board_part = fen.split()[0]
    pieces: Dict[str, str] = {}
    rows = board_part.split('/')
    for row_idx, row in enumerate(rows):
        rank = str(8 - row_idx)
        col_idx = 0
        for char in row:
            if char.isdigit():
                col_idx += int(char)
            else:
                square = f'{FILES[col_idx]}{rank}'
                pieces[square] = char
                col_idx += 1
    return pieces


def sanitize_castling_rights(pieces: Dict[str, str], castling: str = 'KQkq') -> str:
    """
    Filter castling rights (KQkq) ensuring the corresponding King and Rook
    are actually on their initial squares (e1/h1/a1, e8/h8/a8).
    Prevents Stockfish 16 from segfaulting (SIGSEGV) when receiving a partial
    board state with orphaned castling flags.
    """
    if not castling or castling == '-':
        return '-'
    valid_flags = []
    if 'K' in castling and pieces.get('e1') == 'K' and pieces.get('h1') == 'R':
        valid_flags.append('K')
    if 'Q' in castling and pieces.get('e1') == 'K' and pieces.get('a1') == 'R':
        valid_flags.append('Q')
    if 'k' in castling and pieces.get('e8') == 'k' and pieces.get('h8') == 'r':
        valid_flags.append('k')
    if 'q' in castling and pieces.get('e8') == 'k' and pieces.get('a8') == 'r':
        valid_flags.append('q')
    return ''.join(valid_flags) if valid_flags else '-'


def sanitize_en_passant(pieces: Dict[str, str], active_color: str, en_passant: str = '-') -> str:
    """Validate that the FEN en-passant target square is legal given the pawns on the board."""
    if not en_passant or en_passant == '-' or len(en_passant) != 2:
        return '-'
    ep_file, ep_rank = en_passant[0], en_passant[1]
    if ep_file not in FILES or ep_rank not in ('3', '6'):
        return '-'
    if en_passant in pieces:
        return '-'
    if active_color == 'w':
        if ep_rank != '6' or pieces.get(f'{ep_file}5') != 'p' or f'{ep_file}7' in pieces:
            return '-'
    else:
        if ep_rank != '3' or pieces.get(f'{ep_file}4') != 'P' or f'{ep_file}2' in pieces:
            return '-'
    return en_passant


def piece_map_to_fen(
    pieces: Dict[str, str],
    active_color: str = 'w',
    castling: str = 'KQkq',
    en_passant: str = '-',
    halfmove: int = 0,
    fullmove: int = 1,
) -> str:
    """Build a valid FEN string from a piece map {'e4': 'P', ...}."""
    clean_color = 'b' if str(active_color).strip().lower().startswith('b') else 'w'
    clean_castling = sanitize_castling_rights(pieces, castling)
    clean_ep = sanitize_en_passant(pieces, clean_color, en_passant)
    rows = []
    for rank in reversed(RANKS):
        empty_count = 0
        row_str = ''
        for file_char in FILES:
            sq = f'{file_char}{rank}'
            if sq in pieces:
                if empty_count > 0:
                    row_str += str(empty_count)
                    empty_count = 0
                row_str += pieces[sq]
            else:
                empty_count += 1
        if empty_count > 0:
            row_str += str(empty_count)
        rows.append(row_str)
    board_part = '/'.join(rows)
    return f'{board_part} {clean_color} {clean_castling} {clean_ep} {halfmove} {fullmove}'


def sanitize_fen(fen: str) -> str:
    """Sanitize castling rights and en-passant target square of any FEN string."""
    parts = fen.strip().split()
    if not parts:
        return fen
    pieces = fen_to_piece_map(parts[0])
    active_color = parts[1] if len(parts) > 1 else 'w'
    castling = parts[2] if len(parts) > 2 else 'KQkq'
    en_passant = parts[3] if len(parts) > 3 else '-'
    halfmove = int(parts[4]) if len(parts) > 4 and parts[4].isdigit() else 0
    fullmove = int(parts[5]) if len(parts) > 5 and parts[5].isdigit() else 1
    return piece_map_to_fen(
        pieces=pieces,
        active_color=active_color,
        castling=castling,
        en_passant=en_passant,
        halfmove=halfmove,
        fullmove=fullmove,
    )


def apply_move_to_fen(fen: str, from_sq: str, to_sq: str) -> str:
    """Apply a basic move (origin -> destination) to a FEN string."""
    parts = fen.split()
    active_color = parts[1] if len(parts) > 1 else 'w'
    castling = parts[2] if len(parts) > 2 else '-'
    halfmove = int(parts[4]) if len(parts) > 4 else 0
    fullmove = int(parts[5]) if len(parts) > 5 else 1

    pieces = fen_to_piece_map(fen)
    moving_piece = pieces.pop(from_sq, None)
    if moving_piece is not None:
        pieces[to_sq] = moving_piece

    next_color = 'b' if active_color == 'w' else 'w'
    next_fullmove = fullmove + (1 if active_color == 'b' else 0)
    return piece_map_to_fen(
        pieces=pieces,
        active_color=next_color,
        castling=castling,
        en_passant='-',
        halfmove=halfmove + 1,
        fullmove=next_fullmove,
    )


def format_ascii_board(pieces: Dict[str, str]) -> str:
    """Generate a compact 8x8 ASCII board representation for console output."""
    lines = ['    a b c d e f g h', '  +-----------------+']
    for rank in reversed(RANKS):
        row_cells = [pieces.get(f'{f}{rank}', '.') for f in FILES]
        lines.append(f'{rank} | ' + ' '.join(row_cells) + f' | {rank}')
    lines.append('  +-----------------+')
    lines.append('    a b c d e f g h')
    return '\n'.join(lines)
