"""
Association between ArUco marker IDs (0..31) and the 32 chess pieces
via `aruco_pieces_config.json`, including 3D parallax compensation
for tall pieces and automatic board orientation estimation.
"""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING, Union

import cv2
import numpy as np

from chess_irb120 import config
from chess_irb120.board_node.geometry import BoardGeometry, order_quad, unit_square_quad
from chess_irb120.common.board_utils import FILES, piece_map_to_fen

if TYPE_CHECKING:
    from chess_irb120.aruco_node.aruco_detector import DetectedMarker


@dataclass(frozen=True)
class ArucoPieceSpec:
    """Specification of a chess piece associated with an ArUco marker ID."""

    aruco_id: int
    color: str          # "white" or "black"
    piece_type: str     # "P", "R", "N", "B", "Q", "K"
    start_square: str   # "a1" .. "h8"
    label: str          # E.g. "White Pawn a", "Black King"
    glyph: str          # Optional glyph defined in configuration JSON
    height_mm: float = 0.0  # Piece height in mm for robot approach and grasping

    @property
    def fen_symbol(self) -> str:
        """Standard FEN symbol (uppercase for white, lowercase for black)."""
        return self.piece_type.upper() if self.color.lower() == 'white' else self.piece_type.lower()

    @property
    def short_code(self) -> str:
        """Short readable code for OpenCV overlays (e.g., 'wP', 'bK')."""
        prefix = 'w' if self.color.lower() == 'white' else 'b'
        return f'{prefix}{self.piece_type.upper()}'


class ArucoPieceMapper:
    """Loads `aruco_pieces_config.json` and maps ArUco IDs <-> pieces and board state."""

    def __init__(self, config_path: Optional[Union[str, Path]] = None) -> None:
        self.config_path = Path(config_path) if config_path is not None else config.ARUCO_PIECES_CONFIG_PATH
        self._id_map: Dict[int, ArucoPieceSpec] = self._load_config(self.config_path)

    @staticmethod
    def _load_config(path: Path) -> Dict[int, ArucoPieceSpec]:
        if not path.is_file():
            raise FileNotFoundError(f'ArUco-pieces configuration file not found: {path}')

        raw_data = json.loads(path.read_text(encoding='utf-8'))
        mapping: Dict[int, ArucoPieceSpec] = {}
        for key_str, entry in raw_data.items():
            aruco_id = int(key_str)
            mapping[aruco_id] = ArucoPieceSpec(
                aruco_id=aruco_id,
                color=str(entry['color']),
                piece_type=str(entry['piece_type']),
                start_square=str(entry['start_square']),
                label=str(entry['label']),
                glyph=str(entry['glyph']),
                height_mm=float(
                    entry.get('height_mm', config.get_piece_height_mm(str(entry['piece_type'])))
                ),
            )
        return mapping

    @property
    def pieces_by_id(self) -> Dict[int, ArucoPieceSpec]:
        return dict(self._id_map)

    def get_piece(self, aruco_id: int) -> Optional[ArucoPieceSpec]:
        return self._id_map.get(int(aruco_id))

    def enrich_markers(self, markers: List['DetectedMarker']) -> List['DetectedMarker']:
        """Populates chess piece metadata on each detected `DetectedMarker`."""
        for marker in markers:
            spec = self.get_piece(marker.id)
            if spec is not None:
                marker.piece_color = spec.color
                marker.piece_type = spec.piece_type
                marker.fen_symbol = spec.fen_symbol
                marker.piece_short_code = spec.short_code
                marker.start_square = spec.start_square
                marker.piece_label = spec.label
                marker.piece_glyph = spec.glyph
                marker.piece_height_mm = spec.height_mm
        return markers

    def markers_to_board_state(
        self,
        markers: List['DetectedMarker'],
        square_px: int = config.SQUARE_SIZE_PX,
        active_turn: str = 'w',
        nadir_px: Optional[Tuple[float, float]] = None,
        parallax_alpha: float = 0.0,
        margin_px: float = 75.0,
        geom: Optional[BoardGeometry] = None,
    ) -> Dict:
        """
        Converts a list of ArUco markers detected on a rectified 8x8 view
        (`8 * square_px` per side) into an 8x8 square matrix + FEN notation.

        When `parallax_alpha > 0` and `nadir_px` are provided, projects each tall piece's
        top centroid radially toward the optical nadir (`b = t - alpha*(t - n)`)
        to accurately map markers shifted past the board edge back to their base square.

        If `geom` (BoardGeometry) is provided, projects centroids and square centers
        back into raw image/webcam pixel space (u, v) with subpixel accuracy.
        """
        self.enrich_markers(markers)
        grid: List[List[str]] = [['.' for _ in range(8)] for _ in range(8)]
        aruco_id_grid: List[List[Optional[int]]] = [[None for _ in range(8)] for _ in range(8)]
        squares_dict: Dict[str, Dict] = {}
        fen_pieces_map: Dict[str, str] = {}

        board_px = float(8 * square_px)
        use_parallax = parallax_alpha > 0.0 and nadir_px is not None

        for marker in markers:
            cx, cy = marker.center
            if use_parallax:
                if not (-margin_px <= cx <= board_px + margin_px and -margin_px <= cy <= board_px + margin_px):
                    continue
                bx = cx - parallax_alpha * (cx - nadir_px[0])
                by = cy - parallax_alpha * (cy - nadir_px[1])
                if not (-0.25 * square_px <= bx <= board_px + 0.25 * square_px and -0.25 * square_px <= by <= board_px + 0.25 * square_px):
                    continue
            else:
                if not (0.0 <= cx < board_px and 0.0 <= cy < board_px):
                    continue
                bx, by = cx, cy

            marker.base_center = (float(bx), float(by))
            col = min(7, max(0, int(bx // square_px)))
            row = min(7, max(0, int(by // square_px)))
            sq_name = f'{FILES[col]}{8 - row}'
            marker.board_square = sq_name
            aruco_id_grid[row][col] = marker.id

            center_raw_px: Optional[List[float]] = None
            base_center_raw_px: Optional[List[float]] = None
            square_center_raw_px: Optional[List[float]] = None

            if geom is not None:
                c_raw = geom.to_image(np.array([[cx / float(square_px), cy / float(square_px)]]))[0]
                b_raw = geom.to_image(np.array([[bx / float(square_px), by / float(square_px)]]))[0]
                sq_raw = geom.square_center(row, col)

                marker.center_raw = (float(c_raw[0]), float(c_raw[1]))
                marker.base_center_raw = (float(b_raw[0]), float(b_raw[1]))

                center_raw_px = [round(float(c_raw[0]), 2), round(float(c_raw[1]), 2)]
                base_center_raw_px = [round(float(b_raw[0]), 2), round(float(b_raw[1]), 2)]
                square_center_raw_px = [round(float(sq_raw[0]), 2), round(float(sq_raw[1]), 2)]

            fen_char = marker.fen_symbol or '?'
            if fen_char != '?':
                grid[row][col] = fen_char
                fen_pieces_map[sq_name] = fen_char

            squares_dict[sq_name] = {
                'aruco_id': marker.id,
                'color': marker.piece_color,
                'piece_type': marker.piece_type,
                'fen_symbol': marker.fen_symbol,
                'label': marker.piece_label,
                'glyph': marker.piece_glyph,
                'start_square': marker.start_square,
                'height_mm': marker.piece_height_mm,
                'center_px': [round(cx, 1), round(cy, 1)],
                'base_center_px': [round(bx, 1), round(by, 1)],
                'center_raw_px': center_raw_px,
                'base_center_raw_px': base_center_raw_px,
                'square_center_raw_px': square_center_raw_px,
                'confidence': marker.confidence,
            }

        # Exhaustive coordinate mapping for all 64 squares (a1..h8)
        square_centers_raw_px: Dict[str, List[float]] = {}
        square_centers_rectified_px: Dict[str, List[float]] = {}
        for r in range(8):
            for c in range(8):
                sq = f'{FILES[c]}{8 - r}'
                square_centers_rectified_px[sq] = [
                    round(c * square_px + square_px / 2.0, 1),
                    round(r * square_px + square_px / 2.0, 1),
                ]
                if geom is not None:
                    sq_pt = geom.square_center(r, c)
                    square_centers_raw_px[sq] = [round(float(sq_pt[0]), 2), round(float(sq_pt[1]), 2)]

        fen_str = piece_map_to_fen(fen_pieces_map, active_color=active_turn)
        return {
            'fen': fen_str,
            'grid': grid,
            'aruco_id_grid': aruco_id_grid,
            'detected_count': len(squares_dict),
            'squares': squares_dict,
            'square_centers_raw_px': square_centers_raw_px,
            'square_centers_rectified_px': square_centers_rectified_px,
        }

    @staticmethod
    def estimate_parallax_params(
        geom: BoardGeometry,
        raw_shape: Tuple[int, int],
        square_px: int = config.SQUARE_SIZE_PX,
    ) -> Tuple[Tuple[float, float], float]:
        """
        Estimates the optical nadir point projected onto the rectified board (`8 * square_px`)
        and the 3D radial parallax coefficient `alpha = h_piece / Z_camera` from the apparent
        board size in the raw image `(height, width)` and 3D homography decomposition
        when the camera has an oblique tilt (> 25 degrees).
        """
        h_raw, w_raw = raw_shape[:2]
        focal_px = config.ARUCO_CAMERA_FOCAL_FACTOR * float(max(w_raw, h_raw))
        nadir_board = geom.to_board(np.array([[w_raw / 2.0, h_raw / 2.0]], dtype=np.float64))[0]
        nadir_px = (float(nadir_board[0] * square_px), float(nadir_board[1] * square_px))

        try:
            H = np.asarray(geom.board_to_image, dtype=np.float64)
            K_inv = np.array(
                [
                    [1.0 / focal_px, 0.0, -(w_raw / 2.0) / focal_px],
                    [0.0, 1.0 / focal_px, -(h_raw / 2.0) / focal_px],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            M = K_inv @ H
            norm1 = float(np.linalg.norm(M[:, 0]))
            norm2 = float(np.linalg.norm(M[:, 1]))
            if norm1 > 1e-6 and norm2 > 1e-6:
                scale = (norm1 + norm2) / 2.0
                r1 = M[:, 0] / norm1
                r2 = M[:, 1] / norm2
                r3 = np.cross(r1, r2)
                U, _, Vt = np.linalg.svd(np.column_stack([r1, r2, r3]))
                R = U @ Vt
                if np.linalg.det(R) < 0:
                    R[:, 2] *= -1
                tilt_deg = float(np.degrees(np.arccos(np.clip(abs(R[2, 2]), 0.0, 1.0))))
                if tilt_deg > 25.0:
                    t = M[:, 2] / scale
                    c_board = -R.T @ t
                    nadir_px = (float(c_board[0] * square_px), float(c_board[1] * square_px))
        except Exception:
            pass

        pts = geom.outline()
        mean_side_px = float(
            np.mean([np.linalg.norm(pts[(i + 1) % 4] - pts[i]) for i in range(4)])
        )
        z_cam_mm = config.ARUCO_BOARD_PHYSICAL_SIZE_MM * (focal_px / max(mean_side_px, 1.0))
        alpha = min(0.16, config.ARUCO_NOMINAL_CYLINDER_HEIGHT_MM / max(z_cam_mm, 300.0))
        return nadir_px, float(alpha)

    def estimate_board_orientation(
        self,
        raw_markers: List['DetectedMarker'],
        quad: np.ndarray,
        default_turns: int = 0,
    ) -> int:
        """
        Determines how many quarter-turns (0..3) align white pieces at the bottom (ranks 1-2)
        and black pieces at the top (ranks 7-8) when enough pieces are present on the board.
        """
        if len(raw_markers) < 6:
            return default_turns

        ordered = np.asarray(quad, dtype=np.float32).reshape(4, 2)
        best_turns = default_turns
        best_score = -1e9

        for turns in range(4):
            oq_rot = np.roll(ordered, -turns, axis=0) if turns != 0 else ordered
            h_mat = cv2.getPerspectiveTransform(oq_rot, unit_square_quad(800.0))
            centers = np.array([m.center for m in raw_markers], dtype=np.float32).reshape(-1, 1, 2)
            proj = cv2.perspectiveTransform(centers, h_mat).reshape(-1, 2)

            score = 0
            for idx, marker in enumerate(raw_markers):
                piece = self.get_piece(marker.id)
                if piece is None:
                    continue
                y_coord = float(proj[idx, 1])
                if piece.color == 'white':
                    if y_coord > 400.0:
                        score += 2
                    if y_coord > 550.0:
                        score += 3
                else:
                    if y_coord < 400.0:
                        score += 2
                    if y_coord < 250.0:
                        score += 3
            if score > best_score:
                best_score = score
                best_turns = turns

        return best_turns
