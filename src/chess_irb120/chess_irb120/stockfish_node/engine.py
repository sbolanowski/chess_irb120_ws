"""
Direct UCI bridge to the Stockfish chess engine executable (`stockfish_node/engine.py`).

Communicates directly via the standard UCI protocol (`subprocess.Popen`) without relying
on external libraries outside the ROS 2 Jazzy Python environment.
"""

import os
from pathlib import Path
import shutil
import subprocess
import threading
from typing import Iterable, List, Optional, Set, Tuple

from chess_irb120 import config
from chess_irb120.common.board_utils import (
    FILES,
    RANKS,
    fen_to_piece_map,
    piece_map_to_fen,
    sanitize_fen,
)


def resolve_stockfish_binary(
    preferred_path: Optional[str] = None,
    extra_candidates: Iterable[str] = config.STOCKFISH_FALLBACK_PATHS,
) -> Optional[str]:
    """Locate the Stockfish executable by checking explicit paths, PATH, and fallback paths."""
    candidates = []
    if preferred_path:
        candidates.append(preferred_path)
    which_hit = shutil.which('stockfish')
    if which_hit:
        candidates.append(which_hit)
    candidates.extend(extra_candidates)

    for raw in candidates:
        path = Path(raw).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return str(path.resolve())
    return None


class StockfishEngine:
    """Manages a persistent Stockfish UCI subprocess to compute the best move."""

    def __init__(
        self,
        binary_path: Optional[str] = config.STOCKFISH_BINARY_PATH,
        skill_level: int = config.STOCKFISH_SKILL_LEVEL,
        depth: int = config.STOCKFISH_DEPTH,
        think_time_ms: int = config.STOCKFISH_THINK_TIME_MS,
    ) -> None:
        self.binary_path = resolve_stockfish_binary(binary_path)
        self.skill_level = max(0, min(20, int(skill_level)))
        self.depth = max(1, int(depth))
        self.think_time_ms = max(50, int(think_time_ms))

        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._ready = False
        self._engine_name = 'Stockfish'

        if self.binary_path is not None:
            self._start_process()

    @property
    def is_ready(self) -> bool:
        return self._ready and self._proc is not None and self._proc.poll() is None

    @property
    def engine_name(self) -> str:
        return self._engine_name

    def _send_line(self, command: str) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write(command + '\n')
        self._proc.stdin.flush()

    def _read_until(self, prefix: str) -> str:
        assert self._proc is not None and self._proc.stdout is not None
        while True:
            line = self._proc.stdout.readline()
            if not line:
                raise RuntimeError('The Stockfish process terminated unexpectedly.')
            stripped = line.strip()
            if stripped.startswith('id name '):
                self._engine_name = stripped[len('id name '):].strip()
            if stripped.startswith(prefix):
                return stripped

    def _start_process(self) -> bool:
        if self.binary_path is None:
            self._ready = False
            return False

        with self._lock:
            try:
                self._proc = subprocess.Popen(
                    [self.binary_path],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    bufsize=1,
                )
                self._send_line('uci')
                self._read_until('uciok')
                self._send_line(f'setoption name Skill Level value {self.skill_level}')
                self._send_line('isready')
                self._read_until('readyok')
                self._ready = True
                return True
            except Exception:
                self._ready = False
                self.close()
                return False

    def set_skill_level(self, skill_level: int) -> bool:
        """Set the UCI difficulty level (`Skill Level` between 0 and 20)."""
        self.skill_level = max(0, min(20, int(skill_level)))
        if not self.is_ready:
            return False
        with self._lock:
            try:
                self._send_line(f'setoption name Skill Level value {self.skill_level}')
                self._send_line('isready')
                self._read_until('readyok')
                return True
            except Exception:
                self._ready = False
                return False

    @staticmethod
    def _prepare_fen_for_uci(fen: str) -> Tuple[Optional[str], Set[str], Set[str]]:
        """
        Sanitize the FEN string before sending it to Stockfish UCI:
        1. Adjust valid castling rights (KQkq) and en passant targets.
        2. If the camera missed either king ('K' or 'k') in a partial frame,
           insert a temporary virtual king solely for the UCI query and return its squares
           so any virtual-king move can be filtered out.
        """
        sanitized = sanitize_fen(fen)
        parts = sanitized.split()
        if not parts:
            return None, set(), set()

        pieces = fen_to_piece_map(parts[0])
        active_color = parts[1] if len(parts) > 1 else 'w'
        castling = parts[2] if len(parts) > 2 else '-'
        en_passant = parts[3] if len(parts) > 3 else '-'
        halfmove = int(parts[4]) if len(parts) > 4 and parts[4].isdigit() else 0
        fullmove = int(parts[5]) if len(parts) > 5 and parts[5].isdigit() else 1

        real_active_squares = {
            sq for sq, p in pieces.items()
            if (p.isupper() if active_color == 'w' else p.islower())
        }
        if not real_active_squares:
            return None, set(), set()

        # Avoid duplicate kings caused by false positives
        white_kings = [sq for sq, p in pieces.items() if p == 'K']
        for extra_sq in white_kings[1:]:
            pieces[extra_sq] = 'Q'
        black_kings = [sq for sq, p in pieces.items() if p == 'k']
        for extra_sq in black_kings[1:]:
            pieces[extra_sq] = 'q'

        virtual_squares: Set[str] = set()
        if not white_kings:
            candidates_w = ('e1', 'd1', 'f1', 'c1', 'g1', 'b1', 'h1', 'a1') + tuple(
                f'{f}{r}' for r in RANKS for f in FILES
            )
            for sq in candidates_w:
                if sq not in pieces:
                    pieces[sq] = 'K'
                    virtual_squares.add(sq)
                    break

        if not black_kings:
            candidates_b = ('e8', 'd8', 'f8', 'c8', 'g8', 'b8', 'h8', 'a8') + tuple(
                f'{f}{r}' for r in reversed(RANKS) for f in FILES
            )
            for sq in candidates_b:
                if sq not in pieces:
                    pieces[sq] = 'k'
                    virtual_squares.add(sq)
                    break

        uci_fen = piece_map_to_fen(
            pieces=pieces,
            active_color=active_color,
            castling=castling,
            en_passant=en_passant,
            halfmove=halfmove,
            fullmove=fullmove,
        )
        return uci_fen, real_active_squares, virtual_squares

    def _query_uci(
        self,
        uci_fen: str,
        target_depth: int,
        target_ms: int,
        multipv: int = 1,
    ) -> Tuple[Optional[str], List[str]]:
        assert self._proc is not None and self._proc.stdout is not None
        if multipv > 1:
            self._send_line(f'setoption name MultiPV value {multipv}')
        self._send_line(f'position fen {uci_fen}')
        self._send_line('isready')
        self._read_until('readyok')
        self._send_line(f'go depth {target_depth} movetime {target_ms}')

        pv_candidates: List[str] = []
        best_move: Optional[str] = None
        while True:
            line = self._proc.stdout.readline()
            if not line:
                raise RuntimeError('The Stockfish process terminated unexpectedly.')
            stripped = line.strip()
            if ' pv ' in stripped:
                pv_part = stripped.split(' pv ', 1)[1].split()
                if pv_part:
                    mv = pv_part[0]
                    if mv in pv_candidates:
                        pv_candidates.remove(mv)
                    pv_candidates.insert(0, mv)
            if stripped.startswith('bestmove '):
                tokens = stripped.split()
                if len(tokens) >= 2 and tokens[1] not in {'(none)', '0000'}:
                    best_move = tokens[1]
                break

        if multipv > 1:
            self._send_line('setoption name MultiPV value 1')
            self._send_line('isready')
            self._read_until('readyok')

        return best_move, pv_candidates

    def get_best_move(
        self,
        fen: str,
        depth: Optional[int] = None,
        think_time_ms: Optional[int] = None,
    ) -> Optional[str]:
        """
        Query Stockfish for the best move in UCI format (e.g. `'e7e5'`, `'g8f6'`, `'a2a1q'`)
        for the given FEN position.
        """
        uci_fen, real_active_squares, virtual_squares = self._prepare_fen_for_uci(fen)
        if uci_fen is None:
            return None

        if not self.is_ready and not self._start_process():
            return None

        target_depth = self.depth if depth is None else max(1, int(depth))
        target_ms = self.think_time_ms if think_time_ms is None else max(50, int(think_time_ms))
        multipv = 16 if virtual_squares else 1

        for attempt in range(2):
            if not self.is_ready and not self._start_process():
                return None
            with self._lock:
                try:
                    best_move, pv_candidates = self._query_uci(
                        uci_fen=uci_fen,
                        target_depth=target_depth,
                        target_ms=target_ms,
                        multipv=multipv,
                    )
                    if not virtual_squares:
                        return best_move

                    ordered = ([best_move] if best_move else []) + pv_candidates
                    for cand in ordered:
                        if cand and len(cand) >= 4:
                            from_sq, to_sq = cand[:2], cand[2:4]
                            if from_sq in real_active_squares and to_sq not in virtual_squares:
                                return cand
                    return None
                except Exception:
                    self._ready = False
                    self.close()
                    if attempt == 0:
                        # Retry without castling or en passant rights in case the FEN was unstable
                        parts = uci_fen.split()
                        if len(parts) >= 4:
                            parts[2] = '-'
                            parts[3] = '-'
                            uci_fen = ' '.join(parts)
        return None

    def close(self) -> None:
        """Cleanly shut down the Stockfish UCI subprocess."""
        proc = self._proc
        self._proc = None
        self._ready = False
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                proc.stdin.write('quit\n')
                proc.stdin.flush()
                proc.wait(timeout=1.0)
        except Exception:
            if proc.poll() is None:
                proc.kill()
