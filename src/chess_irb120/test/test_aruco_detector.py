"""Tests for the 4x4 ArUco detector in `aruco_node` and its associated piece JSON."""

import numpy as np

from chess_irb120 import config
from chess_irb120.aruco_node.aruco_detector import (
    ArUcoDetectorPipeline,
    detect_and_analyze_all_arucos,
    generate_synthetic_aruco_marker,
)
from chess_irb120.aruco_node.image_processing import load_image
from chess_irb120.aruco_node.piece_mapper import ArucoPieceMapper
from chess_irb120.aruco_node.visualization import render_aruco_verification_panel


def test_aruco_pieces_json_mapping_complete() -> None:
    """Verify that `aruco_pieces_config.json` contains all 32 IDs (0..31) and all 32 starting squares."""
    mapper = ArucoPieceMapper()
    pieces = mapper.pieces_by_id
    assert set(pieces.keys()) == set(range(32))

    white_pieces = [p for p in pieces.values() if p.color == 'white']
    black_pieces = [p for p in pieces.values() if p.color == 'black']
    assert len(white_pieces) == 16
    assert len(black_pieces) == 16

    start_squares = {p.start_square for p in pieces.values()}
    assert len(start_squares) == 32
    assert mapper.get_piece(0).fen_symbol == 'P'
    assert mapper.get_piece(0).height_mm == 133.0
    assert mapper.get_piece(2).fen_symbol == 'B'
    assert mapper.get_piece(2).height_mm == 147.0   # White Bishop (IDs 2 <-> 12 swapped)
    assert mapper.get_piece(8).height_mm == 139.0   # White Rook
    assert mapper.get_piece(10).height_mm == 143.0  # White Knight
    assert mapper.get_piece(12).fen_symbol == 'P'
    assert mapper.get_piece(12).height_mm == 133.0  # White Pawn c (ID 12)
    assert mapper.get_piece(14).height_mm == 148.0  # White Queen
    assert mapper.get_piece(15).fen_symbol == 'K'
    assert mapper.get_piece(15).start_square == 'e1'
    assert mapper.get_piece(15).height_mm == 157.0  # White King
    assert mapper.get_piece(31).fen_symbol == 'k'
    assert mapper.get_piece(31).start_square == 'e8'
    assert mapper.get_piece(31).height_mm == 157.0  # Black King

    # Validate global helper in config.py
    assert config.get_piece_height_mm('pawn') == 133.0
    assert config.get_piece_height_mm('rook') == 139.0
    assert config.get_piece_height_mm('knight') == 143.0
    assert config.get_piece_height_mm('bishop') == 147.0
    assert config.get_piece_height_mm('queen') == 148.0
    assert config.get_piece_height_mm('king') == 157.0


def test_detect_all_32_arucos_on_cell_image() -> None:
    """Test the detection logic migrated from `aruco_vision_cv` on the real 32-ArUco photo."""
    assert config.ARUCO_SAMPLE_IMAGE_PATH.is_file()
    img_bgr = load_image(config.ARUCO_SAMPLE_IMAGE_PATH)

    mapper = ArucoPieceMapper()
    markers, roi_quad = detect_and_analyze_all_arucos(img_bgr, piece_mapper=mapper)

    assert roi_quad.shape == (4, 2)
    assert len(markers) == 32
    assert [m.id for m in markers] == list(range(32))

    for m in markers:
        assert m.piece_type in {'P', 'R', 'N', 'B', 'Q', 'K'}
        assert m.piece_color in {'white', 'black'}
        assert m.piece_glyph is not None
        assert m.confidence > 0.70

    panel = render_aruco_verification_panel(img_bgr, markers)
    assert panel.ndim == 3 and panel.shape[2] == 3


def test_synthetic_arucos_on_rectified_board_to_fen() -> None:
    """Verify conversion of ArUco markers on an 800x800 rectified board to FEN."""
    board_canvas = np.full((800, 800, 3), 235, dtype=np.uint8)
    # Place White King (ID 15 -> e1 = row 7, col 4) and Black King (ID 31 -> e8 = row 0, col 4)
    wk_img, _ = generate_synthetic_aruco_marker(15, canonical_size=60)
    bk_img, _ = generate_synthetic_aruco_marker(31, canonical_size=60)

    # e8 -> x=[400..500], y=[0..100]; e1 -> x=[400..500], y=[700..800]
    board_canvas[20:80, 420:480] = bk_img
    board_canvas[720:780, 420:480] = wk_img

    pipeline = ArUcoDetectorPipeline()
    detected = pipeline.detect_markers_opencv(board_canvas)
    assert {m.id for m in detected} == {15, 31}

    state = pipeline.piece_mapper.markers_to_board_state(detected, square_px=100)
    assert state['detected_count'] == 2
    assert state['squares']['e1']['aruco_id'] == 15
    assert state['squares']['e8']['aruco_id'] == 31
    assert state['fen'].startswith('4k3/8/8/8/8/8/8/4K3 ')
