"""
End-to-end vision pipeline tests on real test images:
- `test_aruco.jpg` : board with 4 individual pieces and ArUco markers.
- `test_2.jpg`     : board with all 32 tall cylindrical pieces and ArUco markers (180 deg rotation).
- `test_3.jpg`     : board with all 32 tall cylindrical pieces in starting position (270 deg rotation).

Workflow executed using `board_node` and `aruco_node`:
1. 8-DOF projective extraction of the 8x8 board (`BoardDetector` from `board_node`).
2. Top-down rectification to 800x800 px and B/W occupancy analysis (`OccupancyDetector` from `board_node`).
3. 4x4 ArUco detection with outer margin (`margin_squares`) to avoid clipping tall edge pieces,
   white-zone recovery on dark tags, and radial 3D parallax compensation toward the
   occupied base square (`ArUcoDetectorPipeline` + `ArucoPieceMapper` from `aruco_node`).
4. Generation of the 8x8 ArUco ID grid (`null` when empty, integer ID when occupied) and FEN.
5. Structured saving under `test/results/<image>/` (`test_aruco/`, `test_2/`, `test_3/`).
"""

from datetime import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pytest

from chess_irb120 import config
from chess_irb120.aruco_node.aruco_detector import ArUcoDetectorPipeline, DetectedMarker
from chess_irb120.aruco_node.piece_mapper import ArucoPieceMapper
from chess_irb120.aruco_node.visualization import render_aruco_board_dashboard
from chess_irb120.board_node.board_detector import BoardDetector
from chess_irb120.board_node.geometry import BoardGeometry
from chess_irb120.board_node.occupancy_detector import OccupancyDetector, OccupancyResult
from chess_irb120.board_node.visualizer import render_board_dashboard
from chess_irb120.common.board_utils import FILES, RANKS, format_ascii_board
from chess_irb120.common.console_style import (
    BOLD,
    badge_info,
    badge_ok,
    hl_move,
    hl_side,
    hl_value,
    kv_line,
    node_tag,
    separator,
    style,
)

TEST_DIR = Path(__file__).resolve().parent
IMG_DIR = TEST_DIR / 'img'
TEST_ARUCO_PATH = IMG_DIR / 'test_aruco.jpg'
TEST_2_PATH = IMG_DIR / 'test_2.jpg'
TEST_3_PATH = IMG_DIR / 'test_3.jpg'
TEST_IMG_PATH = TEST_ARUCO_PATH
RESULTS_DIR = TEST_DIR / 'results'


def format_aruco_id_grid_text(aruco_id_grid: List[List[Optional[int]]]) -> str:
    """Generate an 8x8 ASCII grid showing 'null' or the centered ArUco ID."""
    col_headers = '      ' + '     '.join(FILES)
    sep_line = '   +' + '+'.join(['-----'] * 8) + '+'
    lines = [col_headers, sep_line]

    for r_idx, row in enumerate(aruco_id_grid):
        rank_num = 8 - r_idx
        cells = []
        for val in row:
            if val is None:
                cells.append('null ')
            else:
                cells.append(f'{val:^5d}')
        lines.append(f' {rank_num} |' + '|'.join(cells) + f'| {rank_num}')
        lines.append(sep_line)

    lines.append(col_headers)
    return '\n'.join(lines)


def render_annotated_homography(
    rectified_bgr: np.ndarray,
    occ_result: OccupancyResult,
    markers: List[DetectedMarker],
    square_px: int = config.SQUARE_SIZE_PX,
) -> np.ndarray:
    """
    Generate the 800x800 px rectified homography image annotated with:
    - 8x8 grid and square labels (a1..h8).
    - Translucent overlay highlighting occupied squares by W/B color.
    - ArUco polygons, 3D parallax compensation vector (top -> base), and ID/FEN badge
      centered inside its assigned square without overlaps.
    """
    annotated = rectified_bgr.copy()
    side = 8 * square_px

    # 1. Translucent occupancy overlay
    tint_layer = annotated.copy()
    for r in range(8):
        for c in range(8):
            x1, y1 = c * square_px, r * square_px
            x2, y2 = x1 + square_px, y1 + square_px
            if occ_result.occupied[r, c]:
                color = (50, 200, 50) if occ_result.is_white[r, c] else (50, 50, 220)
                cv2.rectangle(tint_layer, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), color, -1)

    cv2.addWeighted(tint_layer, 0.28, annotated, 0.72, 0, annotated)

    # 2. Square grid lines
    for i in range(1, 8):
        pos = i * square_px
        cv2.line(annotated, (pos, 0), (pos, side), (70, 70, 70), 1, cv2.LINE_AA)
        cv2.line(annotated, (0, pos), (side, pos), (70, 70, 70), 1, cv2.LINE_AA)

    # 3. Border and top occupancy label per square
    for r in range(8):
        for c in range(8):
            x1, y1 = c * square_px, r * square_px
            x2, y2 = x1 + square_px, y1 + square_px
            sq_name = f'{FILES[c]}{8 - r}'
            if occ_result.occupied[r, c]:
                border_color = (0, 230, 0) if occ_result.is_white[r, c] else (0, 60, 255)
                cv2.rectangle(annotated, (x1 + 2, y1 + 2), (x2 - 2, y2 - 2), border_color, 2)
                color_tag = 'W' if occ_result.is_white[r, c] else 'B'
                lbl = f'{sq_name}[{color_tag}] {occ_result.score[r, c]:.2f}'
                cv2.putText(
                    annotated,
                    lbl,
                    (x1 + 5, y1 + 17),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

    # 4. ArUco contours, parallax projection, and badge framed inside its square
    for m in markers:
        pts = np.round(m.corners).astype(np.int32)
        cv2.polylines(annotated, [pts], True, (0, 255, 255), 2, cv2.LINE_AA)

        tx = int(np.clip(round(m.center[0]), 2, side - 3))
        ty = int(np.clip(round(m.center[1]), 2, side - 3))
        bx_f, by_f = m.base_center if m.base_center is not None else m.center
        bx = int(np.clip(round(bx_f), 4, side - 5))
        by = int(np.clip(round(by_f), 4, side - 5))

        if np.hypot(bx - tx, by - ty) > 6.0:
            cv2.line(annotated, (tx, ty), (bx, by), (255, 220, 0), 2, cv2.LINE_AA)
            cv2.circle(annotated, (tx, ty), 3, (0, 255, 255), -1)
        cv2.circle(annotated, (bx, by), 4, (0, 0, 255), -1)

        if m.board_square and len(m.board_square) == 2:
            c_idx = FILES.index(m.board_square[0])
            r_idx = 8 - int(m.board_square[1])
            cell_cx = c_idx * square_px + square_px // 2
            cell_by = r_idx * square_px + square_px - 12
        else:
            cell_cx, cell_by = bx, by

        badge_text = f'ID:{m.id} [{m.fen_symbol}]'
        (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        tx_box = max(3, min(side - tw - 4, cell_cx - tw // 2))
        ty_box = max(th + 4, min(side - 6, cell_by))
        cv2.rectangle(
            annotated,
            (tx_box - 3, ty_box - th - 3),
            (tx_box + tw + 3, ty_box + 3),
            (15, 15, 15),
            -1,
        )
        cv2.rectangle(
            annotated,
            (tx_box - 3, ty_box - th - 3),
            (tx_box + tw + 3, ty_box + 3),
            (0, 255, 255),
            1,
        )
        cv2.putText(
            annotated,
            badge_text,
            (tx_box, ty_box),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # 5. Reference coordinates a..h and 1..8
    for c_idx, file_char in enumerate(FILES):
        cv2.putText(
            annotated,
            file_char,
            (c_idx * square_px + square_px // 2 - 4, side - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (210, 210, 210),
            1,
            cv2.LINE_AA,
        )
    for r_idx, rank_char in enumerate(reversed(RANKS)):
        cv2.putText(
            annotated,
            rank_char,
            (4, r_idx * square_px + square_px // 2 + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (210, 210, 210),
            1,
            cv2.LINE_AA,
        )

    return annotated


def render_padded_aruco_capture(
    raw_bgr: np.ndarray,
    geom: BoardGeometry,
    markers: List[DetectedMarker],
    margin_squares: float = config.ARUCO_MARGIN_SQUARES,
    vis_square_px: int = 100,
) -> np.ndarray:
    """
    Render the padded capture with outer margin (`margin_squares`), showing how
    `aruco_node` captures intact ArUcos on tall pieces protruding beyond the 8x8 border
    and projects them onto the center of their occupied base square.
    """
    padded = geom.rectify(raw_bgr, square_px=vis_square_px, margin_squares=margin_squares)
    off = int(round(margin_squares * vis_square_px))
    board_span = 8 * vis_square_px

    # Draw inner 8x8 grid in green
    for i in range(9):
        pos = off + i * vis_square_px
        thickness = 2 if i in (0, 8) else 1
        cv2.line(padded, (pos, off), (pos, off + board_span), (0, 220, 0), thickness, cv2.LINE_AA)
        cv2.line(padded, (off, pos), (off + board_span, pos), (0, 220, 0), thickness, cv2.LINE_AA)

    scale_ratio = float(vis_square_px) / float(config.SQUARE_SIZE_PX)
    for m in markers:
        pts_pad = np.round(m.corners * scale_ratio + off).astype(np.int32)
        cv2.polylines(padded, [pts_pad], True, (0, 255, 255), 2, cv2.LINE_AA)

        tx = int(round(m.center[0] * scale_ratio + off))
        ty = int(round(m.center[1] * scale_ratio + off))
        bx_f, by_f = m.base_center if m.base_center is not None else m.center
        bx = int(round(bx_f * scale_ratio + off))
        by = int(round(by_f * scale_ratio + off))

        cv2.arrowedLine(padded, (tx, ty), (bx, by), (255, 200, 0), 2, cv2.LINE_AA, tipLength=0.22)
        lbl = f'{m.id}:{m.board_square}'
        cv2.putText(
            padded,
            lbl,
            (tx - 18, max(15, ty - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return padded


def run_pipeline_on_image(
    image_path: Path = TEST_ARUCO_PATH,
    results_dir: Path = RESULTS_DIR,
    subfolder: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run the full vision pipeline (`board_node` + `aruco_node`) on `image_path`
    and save artifacts under `results_dir`.
    """
    if not image_path.is_file():
        raise FileNotFoundError(f'Test image not found: {image_path}')

    raw_bgr = cv2.imread(str(image_path))
    if raw_bgr is None:
        raise ValueError(f'Could not decode image: {image_path}')

    h_raw, w_raw = raw_bgr.shape[:2]

    # Phase 1 (board_node): 8-DOF projective 8x8 board extraction and initial occupancy
    detector = BoardDetector()
    geom_init: Optional[BoardGeometry] = detector.detect(raw_bgr)
    if geom_init is None:
        raise RuntimeError(f'BoardDetector failed to extract the board in {image_path}.')

    occ_detector = OccupancyDetector(square_px=config.SQUARE_SIZE_PX)
    occ_init = occ_detector.detect(geom_init.rectify(raw_bgr, square_px=config.SQUARE_SIZE_PX))

    # Phase 2 (aruco_node): Canonical orientation + padded capture + 3D parallax -> FEN
    mapper = ArucoPieceMapper(config.ARUCO_PIECES_CONFIG_PATH)
    pipeline = ArUcoDetectorPipeline(piece_mapper=mapper)
    markers, board_state, geom = pipeline.detect_board_state_from_geometry(
        raw_bgr=raw_bgr,
        geom=geom_init,
        occupied_matrix=occ_init.occupied,
        square_px=config.SQUARE_SIZE_PX,
    )

    # 800x800 rectification and occupancy aligned with the final canonical orientation
    rectified_bgr = geom.rectify(raw_bgr, square_px=config.SQUARE_SIZE_PX)
    occ_result = occ_detector.detect(rectified_bgr)
    corners_px = geom.outline().tolist()
    turns = int(geom.rotation)

    aruco_id_grid: List[List[Optional[int]]] = board_state['aruco_id_grid']
    fen_str: str = board_state['fen']
    grid_chars: List[List[str]] = board_state['grid']

    # Phase 3: Save outputs under the image-specific subfolder
    stem = image_path.stem
    sub_name = subfolder if subfolder is not None else stem
    target_dir = results_dir / sub_name
    target_dir.mkdir(parents=True, exist_ok=True)

    clean_rect_path = target_dir / 'rectified_board_800x800_clean.png'
    cv2.imwrite(str(clean_rect_path), rectified_bgr)

    annotated_homography = render_annotated_homography(
        rectified_bgr=rectified_bgr,
        occ_result=occ_result,
        markers=markers,
        square_px=config.SQUARE_SIZE_PX,
    )
    annotated_path = target_dir / 'rectified_board_800x800_occupancy.png'
    cv2.imwrite(str(annotated_path), annotated_homography)

    padded_capture_bgr = render_padded_aruco_capture(
        raw_bgr=raw_bgr,
        geom=geom,
        markers=markers,
    )
    padded_path = target_dir / 'padded_aruco_offset.png'
    cv2.imwrite(str(padded_path), padded_capture_bgr)

    dashboard_bgr = render_board_dashboard(
        rectified_bgr=rectified_bgr,
        occupancy=occ_result,
        frame_id=stem,
        square_px=config.SQUARE_SIZE_PX,
    )
    dashboard_path = target_dir / 'board_dashboard.png'
    cv2.imwrite(str(dashboard_path), dashboard_bgr)

    aruco_dashboard_bgr = render_aruco_board_dashboard(
        board_state=board_state,
        frame_id=stem,
        rectified_bgr=rectified_bgr,
        occupancy=occ_result,
        square_px=config.SQUARE_SIZE_PX,
    )
    aruco_dashboard_path = target_dir / 'aruco_dashboard.png'
    cv2.imwrite(str(aruco_dashboard_path), aruco_dashboard_bgr)

    output_data: Dict[str, Any] = {
        'timestamp': datetime.now().isoformat(),
        'image_source': {
            'path': str(image_path),
            'filename': image_path.name,
            'resolution': [w_raw, h_raw],
        },
        'board_geometry': {
            'corners_px': corners_px,
            'rotation_turns': turns,
            'rectified_size_px': [config.BOARD_WARP_SIZE, config.BOARD_WARP_SIZE],
            'square_size_px': config.SQUARE_SIZE_PX,
            'aruco_margin_squares': config.ARUCO_MARGIN_SQUARES,
            'nadir_px': board_state.get('nadir_px'),
            'parallax_alpha': board_state.get('parallax_alpha'),
        },
        'occupancy': {
            'total_occupied': int(occ_result.count),
            'white_count': int(occ_result.white_count),
            'black_count': int(occ_result.black_count),
            'occupied_matrix': occ_result.occupied.tolist(),
            'is_white_matrix': occ_result.is_white.tolist(),
            'scores_matrix': np.round(occ_result.score, 3).tolist(),
        },
        'aruco_detection': {
            'detected_count': len(markers),
            'markers': [
                {
                    'aruco_id': m.id,
                    'square': m.board_square,
                    'piece_color': m.piece_color,
                    'piece_type': m.piece_type,
                    'fen_symbol': m.fen_symbol,
                    'label': m.piece_label,
                    'center_px': [round(m.center[0], 2), round(m.center[1], 2)],
                    'base_center_px': (
                        [round(m.base_center[0], 2), round(m.base_center[1], 2)]
                        if m.base_center is not None
                        else [round(m.center[0], 2), round(m.center[1], 2)]
                    ),
                    'center_raw_px': (
                        [round(m.center_raw[0], 2), round(m.center_raw[1], 2)]
                        if getattr(m, 'center_raw', None) is not None
                        else None
                    ),
                    'base_center_raw_px': (
                        [round(m.base_center_raw[0], 2), round(m.base_center_raw[1], 2)]
                        if getattr(m, 'base_center_raw', None) is not None
                        else None
                    ),
                    'confidence': round(m.confidence, 3),
                    'orientation_deg': round(m.orientation_deg, 2),
                }
                for m in markers
            ],
            'aruco_id_grid': aruco_id_grid,
        },
        'board_state': {
            'fen': fen_str,
            'piece_grid': grid_chars,
            'squares': board_state['squares'],
        },
        'generated_files': {
            'rectified_clean': str(clean_rect_path),
            'rectified_annotated': str(annotated_path),
            'padded_aruco_offset': str(padded_path),
            'dashboard': str(dashboard_path),
            'aruco_dashboard': str(aruco_dashboard_path),
        },
    }

    json_path = target_dir / 'pipeline_results.json'
    json_path.write_text(json.dumps(output_data, indent=2), encoding='utf-8')

    grid_text = format_aruco_id_grid_text(aruco_id_grid)
    piece_map = {sq: info['fen_symbol'] for sq, info in board_state['squares'].items()}
    ascii_board = format_ascii_board(piece_map)

    log_lines = [
        '================================================================================',
        f'EXECUTION REPORT: VISION PIPELINE ({image_path.name})',
        '================================================================================',
        f'Date / Time           : {output_data["timestamp"]}',
        f'Input image           : {image_path} ({w_raw}x{h_raw} px)',
        f'Board corners (px)    : {corners_px}',
        f'Canonical rotation    : {turns * 90} deg ({turns} quarter-turns)',
        f'Rectified homography  : {config.BOARD_WARP_SIZE}x{config.BOARD_WARP_SIZE} px ({config.SQUARE_SIZE_PX} px/square)',
        f'ArUco capture offset  : +{config.ARUCO_MARGIN_SQUARES} squares per edge (parallax_alpha={board_state.get("parallax_alpha")})',
        '--------------------------------------------------------------------------------',
        '1. OCCUPANCY RESULTS (board_node)',
        '--------------------------------------------------------------------------------',
        f'Total occupied squares  : {occ_result.count} (White={occ_result.white_count}, Black={occ_result.black_count})',
        'Detected occupied squares:',
    ]
    for r in range(8):
        for c in range(8):
            if occ_result.occupied[r, c]:
                sq = f'{FILES[c]}{8 - r}'
                side = 'WHITE' if occ_result.is_white[r, c] else 'BLACK'
                log_lines.append(f'  - {sq}: Occupied={side} (score={occ_result.score[r, c]:.3f})')

    log_lines.extend([
        '--------------------------------------------------------------------------------',
        '2. ARUCO AND PIECE DETECTION RESULTS (aruco_node)',
        '--------------------------------------------------------------------------------',
        f'Total ArUcos detected   : {len(markers)}',
    ])
    for m in markers:
        bx_f, by_f = m.base_center if m.base_center is not None else m.center
        log_lines.append(
            f'  - ID {m.id:2d} -> Square {m.board_square}: {m.piece_label} '
            f"(FEN='{m.fen_symbol}', Color={m.piece_color}, "
            f'Top={m.center[0]:.1f},{m.center[1]:.1f} -> Base={bx_f:.1f},{by_f:.1f})'
        )

    log_lines.extend([
        '--------------------------------------------------------------------------------',
        '3. 8x8 ARUCO ID MATRIX GRID (null = no piece identified)',
        '--------------------------------------------------------------------------------',
        grid_text,
        '',
        'JSON representation of the 8x8 matrix:',
        json.dumps(aruco_id_grid, indent=2),
        '--------------------------------------------------------------------------------',
        '4. FORMAL BOARD STATE IN FEN NOTATION',
        '--------------------------------------------------------------------------------',
        f'FEN : {fen_str}',
        '',
        'ASCII Board:',
        ascii_board,
        '--------------------------------------------------------------------------------',
        '5. GENERATED FILES',
        '--------------------------------------------------------------------------------',
        f'  - Output directory              : {target_dir}',
        f'  - 800x800 image with occupancy  : {annotated_path.name}',
        f'  - Padded ArUco capture          : {padded_path.name}',
        f'  - Full graphical dashboard      : {dashboard_path.name}',
        f'  - Clean rectified image         : {clean_rect_path.name}',
        f'  - Structured JSON data          : {json_path.name}',
        '================================================================================',
    ])

    log_path = target_dir / 'pipeline_results.log'
    log_path.write_text('\n'.join(log_lines) + '\n', encoding='utf-8')
    output_data['generated_files']['log'] = str(log_path)
    output_data['generated_files']['json'] = str(json_path)

    return output_data


# ==============================================================================
# PYTEST TESTS
# ==============================================================================
def test_pipeline_aruco_image_extraction() -> None:
    """Verify full pipeline execution on test_aruco.jpg (4 pieces)."""
    assert TEST_ARUCO_PATH.is_file(), f'Missing test image: {TEST_ARUCO_PATH}'

    results = run_pipeline_on_image(TEST_ARUCO_PATH, RESULTS_DIR, subfolder='test_aruco')

    assert len(results['board_geometry']['corners_px']) == 4
    assert results['board_geometry']['rectified_size_px'] == [800, 800]

    occ = results['occupancy']
    assert occ['total_occupied'] == 4
    assert occ['white_count'] == 2
    assert occ['black_count'] == 2

    aruco_det = results['aruco_detection']
    assert aruco_det['detected_count'] == 4
    detected_ids = {m['aruco_id'] for m in aruco_det['markers']}
    assert detected_ids == {0, 1, 30, 31}

    squares_map = {m['square']: m['aruco_id'] for m in aruco_det['markers']}
    assert squares_map.get('b3') == 31
    assert squares_map.get('c5') == 30
    assert squares_map.get('g4') == 0
    assert squares_map.get('g6') == 1

    grid = aruco_det['aruco_id_grid']
    assert len(grid) == 8 and all(len(row) == 8 for row in grid)
    assert grid[5][1] == 31
    assert grid[3][2] == 30
    assert grid[4][6] == 0
    assert grid[2][6] == 1

    for r in range(8):
        for c in range(8):
            if (r, c) not in {(5, 1), (3, 2), (4, 6), (2, 6)}:
                assert grid[r][c] is None

    assert results['board_state']['fen'].startswith('8/8/6P1/2q5/6P1/1k6/8/8 ')

    for fpath_str in results['generated_files'].values():
        fpath = Path(fpath_str)
        assert fpath.is_file() and fpath.stat().st_size > 0

    annotated_img = cv2.imread(results['generated_files']['rectified_annotated'])
    assert annotated_img is not None and annotated_img.shape == (800, 800, 3)


def test_pipeline_test_2_all_32_pieces() -> None:
    """Verify extraction and detection of all 32 ArUco pieces on test_2.jpg."""
    assert TEST_2_PATH.is_file(), f'Missing test image: {TEST_2_PATH}'

    results = run_pipeline_on_image(TEST_2_PATH, RESULTS_DIR, subfolder='test_2')

    assert results['image_source']['resolution'] == [4032, 3024]
    assert results['board_geometry']['rectified_size_px'] == [800, 800]
    assert results['board_geometry']['rotation_turns'] == 2

    occ = results['occupancy']
    assert occ['white_count'] == 16
    assert occ['black_count'] >= 16

    aruco_det = results['aruco_detection']
    assert aruco_det['detected_count'] == 32
    detected_ids = {m['aruco_id'] for m in aruco_det['markers']}
    assert detected_ids == set(range(32))

    grid = aruco_det['aruco_id_grid']
    non_null = [cell for row in grid for cell in row if cell is not None]
    assert len(non_null) == 32
    assert set(non_null) == set(range(32))

    # Verify moves made in test_2 relative to the starting position (g1->h3, g8->f6, a7->a6)
    squares_map = {m['square']: m['aruco_id'] for m in aruco_det['markers']}
    assert 'g1' not in squares_map and squares_map.get('h3') == 10
    assert 'g8' not in squares_map and squares_map.get('f6') == 26
    assert 'a7' not in squares_map and squares_map.get('a6') == 21
    assert results['board_state']['fen'].startswith(
        'rnbkqb1r/1ppppppp/p4n2/8/8/7N/PPPPPPPP/RNBKQB1R '
    )

    annotated_img = cv2.imread(results['generated_files']['rectified_annotated'])
    assert annotated_img is not None and annotated_img.shape == (800, 800, 3)


def test_pipeline_test_3_all_32_pieces() -> None:
    """Verify extraction and detection of all 32 pieces in starting position on test_3.jpg."""
    assert TEST_3_PATH.is_file(), f'Missing test image: {TEST_3_PATH}'

    results = run_pipeline_on_image(TEST_3_PATH, RESULTS_DIR, subfolder='test_3')

    assert results['image_source']['resolution'] == [3024, 4032]
    assert results['board_geometry']['rectified_size_px'] == [800, 800]
    assert results['board_geometry']['rotation_turns'] == 3

    occ = results['occupancy']
    assert occ['total_occupied'] == 32
    assert occ['white_count'] == 16
    assert occ['black_count'] == 16

    aruco_det = results['aruco_detection']
    assert aruco_det['detected_count'] == 32
    detected_ids = {m['aruco_id'] for m in aruco_det['markers']}
    assert detected_ids == set(range(32))

    grid = aruco_det['aruco_id_grid']
    non_null = [cell for row in grid for cell in row if cell is not None]
    assert len(non_null) == 32
    assert set(non_null) == set(range(32))

    # Ranks 8, 7, 2, 1 are completely occupied and ranks 6, 5, 4, 3 are completely empty (null)
    for r in (0, 1, 6, 7):
        assert all(cell is not None for cell in grid[r])
    for r in (2, 3, 4, 5):
        assert all(cell is None for cell in grid[r])

    assert results['board_state']['fen'].startswith(
        'rnbkqbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBKQBNR '
    )

    annotated_img = cv2.imread(results['generated_files']['rectified_annotated'])
    assert annotated_img is not None and annotated_img.shape == (800, 800, 3)


def test_pipeline_aruco_ros2_node_contract(monkeypatch) -> None:
    """Verify that the real ROS 2 nodes (BoardNode and ArucoNode) process all 3 images."""
    rclpy = pytest.importorskip('rclpy')
    monkeypatch.setenv('ROS_DOMAIN_ID', '95')
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.parameter import Parameter
    from cv_bridge import CvBridge
    from sensor_msgs.msg import Image
    from std_msgs.msg import String

    from chess_irb120.board_node.node import BoardNode
    from chess_irb120.aruco_node.node import ArucoNode

    expected_cases = [
        (TEST_ARUCO_PATH, 4, '8/8/6P1/2q5/6P1/1k6/8/8 '),
        (TEST_2_PATH, 32, 'rnbkqb1r/1ppppppp/p4n2/8/8/7N/PPPPPPPP/RNBKQB1R '),
        (TEST_3_PATH, 32, 'rnbkqbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBKQBNR '),
    ]

    rclpy.init()
    try:
        bnode = BoardNode()
        bnode._window.close()
        bnode._window.enabled = False
        bnode.set_parameters([Parameter('enable_gui', Parameter.Type.BOOL, False)])

        anode = ArucoNode()
        anode._window.close()
        anode._window.enabled = False
        anode.set_parameters([
            Parameter('active_detection', Parameter.Type.BOOL, True),
            Parameter('enable_gui', Parameter.Type.BOOL, False),
        ])
        anode._active_detection = True

        harness = rclpy.create_node('aruco_test_harness')
        raw_pub = harness.create_publisher(Image, config.TOPIC_RAW_IMAGE, 10)

        received_states: List[Dict] = []
        received_vis: List[np.ndarray] = []
        sub = harness.create_subscription(
            String,
            config.TOPIC_BOARD_STATE,
            lambda m: received_states.append(json.loads(m.data)),
            10,
        )
        vis_sub = harness.create_subscription(
            Image,
            config.TOPIC_ARUCO_VISUALIZATION,
            lambda m: received_vis.append(CvBridge().imgmsg_to_cv2(m, desired_encoding='bgr8')),
            10,
        )
        _ = (sub, vis_sub)

        executor = SingleThreadedExecutor()
        executor.add_node(bnode)
        executor.add_node(anode)
        executor.add_node(harness)

        bridge = CvBridge()

        for img_path, exp_count, exp_fen_prefix in expected_cases:
            received_states.clear()
            received_vis.clear()
            # Force clean recalibration between images taken with different cameras/angles
            bnode._is_calibrated = False
            bnode._geometry = None

            img_bgr = cv2.imread(str(img_path))
            assert img_bgr is not None
            img_msg = bridge.cv2_to_imgmsg(img_bgr, encoding='bgr8')
            img_msg.header.frame_id = img_path.stem
            raw_pub.publish(img_msg)

            for _ in range(50):
                executor.spin_once(timeout_sec=0.05)
                if received_states and received_vis:
                    break

            assert len(received_states) == 1, f'No state received for {img_path.name}'
            assert len(received_vis) == 1 and received_vis[0].ndim == 3
            state = received_states[0]
            assert state['detection_mode'] == 'aruco'
            assert state['detected_count'] == exp_count
            assert state['fen'].startswith(exp_fen_prefix)
    finally:
        harness.destroy_node()
        bnode.destroy_node()
        anode.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main() -> int:
    """CLI entry point that runs and displays the pipeline for all 3 images."""
    images = [
        ('test_aruco.jpg', TEST_ARUCO_PATH),
        ('test_2.jpg', TEST_2_PATH),
        ('test_3.jpg', TEST_3_PATH),
    ]

    print(separator('='))
    print(
        f"{badge_info('PIPELINE')} {node_tag('vision_test')} "
        f"{style('FULL EXECUTION ON test_aruco.jpg, test_2.jpg, AND test_3.jpg', BOLD)}"
    )
    print(separator('='))

    for label, path in images:
        print(f"\n{style(f'>>> PROCESSING: {label} <<<', BOLD)}")
        results = run_pipeline_on_image(path, RESULTS_DIR)

        occ = results['occupancy']
        aruco_det = results['aruco_detection']
        board_state = results['board_state']
        gen_files = results['generated_files']
        geom_info = results['board_geometry']

        print(kv_line('Input image', hl_value(str(path))))
        print(
            kv_line(
                'Resolution',
                f"{results['image_source']['resolution'][0]}x{results['image_source']['resolution'][1]} px",
            )
        )
        print(
            kv_line(
                'Canonical rotation',
                f"{geom_info['rotation_turns'] * 90} deg ({geom_info['rotation_turns']} quarter-turns)",
            )
        )
        print(
            kv_line(
                '8x8 Occupancy',
                f"{hl_value(occ['total_occupied'])} squares ({hl_side('W')}={occ['white_count']}, {hl_side('B')}={occ['black_count']})",
            )
        )
        print(kv_line('ArUcos detected', hl_value(aruco_det['detected_count'])))
        print(kv_line('FEN Notation', hl_move(board_state['fen'])))
        print(separator('-'))
        print(style(f'8x8 ARUCO ID MATRIX GRID ({label}):', BOLD))
        print(format_aruco_id_grid_text(aruco_det['aruco_id_grid']))
        print(separator('-'))
        print(style(f'GENERATED FILES ({label}):', BOLD))
        for key, path_str in gen_files.items():
            print(f'  - {key:<20}: {hl_value(path_str)}')

    print(separator('='))
    print(
        f"{badge_ok('PASS')} Pipeline completed and verified successfully across all 3 images."
    )
    print(separator('='))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
