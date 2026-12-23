"""
Test Suite and Visual Stage Generator for the Synthetic Pipeline.
(chess_irb120/test/test_synthetic_flow_stages.py)

Generates and saves in the results folder (test/results/synthetic_flow_stages/)
individual images for each stage of the full workflow:
1. Original camera view with table and fiducial ArUco detection (01_raw_camera_table_detection.png).
2. Segmented and rectified 800x800 board with a1..h8 squares and move (02_rectified_board_segmentation.png).
3. Unified 2x2 digital twin of occupancy and chess board (03_occupancy_digital_twin.png).
4. Metric plane of the physical slotted table {T} (905x697 mm) with motion vector(s) (04_table_metric_plane.png).
5. Cartesian robot workspace {B} with r<=580 mm envelope and JSON payload for Windows (05_robot_workspace_and_payload.png).
6. Panoramic summary sheet of the complete pipeline (06_pipeline_flow_summary.png).
7. Structured JSON dump of telemetry and kinematics (pipeline_data.json).
"""

from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List, Optional, Tuple

import cv2
import cv2.aruco as aruco
import matplotlib
matplotlib.use('Agg')
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pytest

from chess_irb120 import config
from chess_irb120.aruco_node.visualization import render_aruco_board_dashboard
from chess_irb120.board_node.occupancy_detector import OccupancyResult
from chess_irb120.common.board_utils import FILES, RANKS
from chess_irb120.common.table_calibrator import TableCalibrator
from test_synthetic_table_pipeline import render_synthetic_table_scene

# Import Windows bridge from scripts/
SCRIPTS_DIR = config.WORKSPACE_ROOT / 'scripts'
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
try:
    from windows_robot_bridge import execute_robot_movements
except ImportError:
    execute_robot_movements = None

TEST_DIR = Path(__file__).resolve().parent
RESULTS_BASE_DIR = TEST_DIR / 'results' / 'synthetic_flow_stages'
ARTIFACTS_DIR = Path('/Users/sam_bolanowski/.gemini/antigravity/brain/16615d6c-c27b-47fe-8fd3-f907ffee9fb4')

FLOW_CASES = [
    {
        "id": "case_a_yaw_0",
        "name": "Case A: Orthogonal Centered (0.0°)",
        "center_mm": (335.0, 0.0),
        "angle_deg": 0.0,
        "uci_move": "e7e5",
        "is_capture": False,
        "desc": "Black pawn opening e7 -> e5",
        "fen": "4k3/4p3/8/3n4/3PP3/8/8/4K3 b - - 0 1",
        "pieces": {
            'e7': {'aruco_id': 20, 'name': 'Black Pawn', 'type': 'p', 'color': 'black', 'height_mm': 133.0},
            'e8': {'aruco_id': 31, 'name': 'Black King', 'type': 'k', 'color': 'black', 'height_mm': 157.0},
            'd5': {'aruco_id': 18, 'name': 'Black Knight', 'type': 'n', 'color': 'black', 'height_mm': 143.0},
            'e4': {'aruco_id': 4, 'name': 'White Pawn', 'type': 'P', 'color': 'white', 'height_mm': 133.0},
            'd4': {'aruco_id': 3, 'name': 'White Pawn', 'type': 'P', 'color': 'white', 'height_mm': 133.0},
            'e1': {'aruco_id': 15, 'name': 'White King', 'type': 'K', 'color': 'white', 'height_mm': 157.0},
        }
    },
    {
        "id": "case_b_yaw_plus20",
        "name": "Case B: Tilted Left (+20.0°)",
        "center_mm": (335.0, -45.0),
        "angle_deg": 20.0,
        "uci_move": "d7d5",
        "is_capture": False,
        "desc": "Black queen's pawn advance d7 -> d5 with counter-clockwise rotated board",
        "fen": "3qk3/3p4/8/8/3PP3/8/8/4K3 b - - 0 1",
        "pieces": {
            'd7': {'aruco_id': 19, 'name': 'Black Pawn', 'type': 'p', 'color': 'black', 'height_mm': 133.0},
            'd8': {'aruco_id': 30, 'name': 'Black Queen', 'type': 'q', 'color': 'black', 'height_mm': 150.0},
            'e8': {'aruco_id': 31, 'name': 'Black King', 'type': 'k', 'color': 'black', 'height_mm': 157.0},
            'e4': {'aruco_id': 4, 'name': 'White Pawn', 'type': 'P', 'color': 'white', 'height_mm': 133.0},
            'd4': {'aruco_id': 3, 'name': 'White Pawn', 'type': 'P', 'color': 'white', 'height_mm': 133.0},
            'e1': {'aruco_id': 15, 'name': 'White King', 'type': 'K', 'color': 'white', 'height_mm': 157.0},
        }
    },
    {
        "id": "case_c_yaw_minus25",
        "name": "Case C: Tilted Right (-25.0°) with Capture",
        "center_mm": (335.0, 45.0),
        "angle_deg": -25.0,
        "uci_move": "d5e4",
        "is_capture": True,
        "desc": "Black knight on d5 captures white pawn on e4 (2 sub-motions)",
        "fen": "4k3/8/8/3n4/4P3/8/8/4K3 b - - 0 1",
        "pieces": {
            'd5': {'aruco_id': 18, 'name': 'Black Knight', 'type': 'n', 'color': 'black', 'height_mm': 143.0},
            'e8': {'aruco_id': 31, 'name': 'Black King', 'type': 'k', 'color': 'black', 'height_mm': 157.0},
            'e4': {'aruco_id': 4, 'name': 'White Pawn', 'type': 'P', 'color': 'white', 'height_mm': 133.0},
            'e1': {'aruco_id': 15, 'name': 'White King', 'type': 'K', 'color': 'white', 'height_mm': 157.0},
        }
    },
]


# ==============================================================================
# PER-STAGE RENDERING FUNCTIONS
# ==============================================================================

def render_stage_01_cam_table_detection(
    scene: Dict[str, Any],
    calib: TableCalibrator,
    case_info: Dict[str, Any],
) -> np.ndarray:
    """Stage 1: Original camera image annotated with table ArUco detection,
    aluminum table perimeter outline, and rotated chessboard bounding box."""
    img = scene['cam_frame'].copy()
    h, w = img.shape[:2]

    # 1. Project perimeter of the area calibrated by the 4 ArUcos (60..63) onto the camera
    H_t2c = scene['H_t2c_groundtruth']
    l_mm, w_mm = scene['canvas_size_mm']
    table_corners_tbl = np.array([
        [0.0, 0.0, 1.0],
        [float(l_mm), 0.0, 1.0],
        [float(l_mm), float(w_mm), 1.0],
        [0.0, float(w_mm), 1.0],
    ], dtype=np.float64)
    table_corners_cam = (H_t2c @ table_corners_tbl.T).T
    pts_tbl_cam = (table_corners_cam[:, :2] / table_corners_cam[:, 2:]).astype(np.int32)

    # Draw table perimeter outline
    cv2.polylines(img, [pts_tbl_cam], isClosed=True, color=(0, 215, 255), thickness=2, lineType=cv2.LINE_AA)

    # 2. Draw detected table ArUcos (60, 61, 62, 63)
    corner_labels = {
        60: "60 (Near-Left)",
        61: "61 (Far-Left)",
        62: "62 (Far-Right)",
        63: "63 (Near-Right)",
    }
    for mid, center_px in calib.last_detected_corners_px.items():
        cx, cy = int(round(center_px[0])), int(round(center_px[1]))
        cv2.circle(img, (cx, cy), 5, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), 18, (0, 255, 0), 2, cv2.LINE_AA)

        lbl = corner_labels.get(mid, f"ID:{mid}")
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        tx = max(10, min(w - tw - 10, cx - tw // 2))
        ty = cy - 22 if cy > 35 else cy + 30
        cv2.rectangle(img, (tx - 4, ty - th - 4), (tx + tw + 4, ty + 4), (15, 15, 15), -1)
        cv2.rectangle(img, (tx - 4, ty - th - 4), (tx + tw + 4, ty + 4), (0, 255, 0), 1)
        cv2.putText(img, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

    # 3. Draw chessboard contours (outer border in magenta, playing area in cyan)
    corners_b_cam = scene['corners_b_cam_px'].astype(np.int32)
    cv2.polylines(img, [corners_b_cam], isClosed=True, color=(255, 0, 255), thickness=2, lineType=cv2.LINE_AA)

    # 4. Top informational HUD
    hud = img.copy()
    cv2.rectangle(hud, (0, 0), (w, 55), (15, 18, 25), -1)
    cv2.addWeighted(hud, 0.85, img, 0.15, 0, img)

    title_txt = f"STAGE 1: TABLE AND FIDUCIAL ARUCO DETECTION — {case_info['name'].upper()}"
    cv2.putText(img, title_txt, (15, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 230, 255), 2, cv2.LINE_AA)

    det_str = ", ".join(str(i) for i in sorted(calib.last_detected_corners_px.keys()))
    rmse = getattr(calib, 'calibration_rmse_mm', 0.0)
    info_txt = (
        f"Calibration: OK | Table ArUcos: [{det_str}] | Reprojection RMSE: {rmse:.3f} mm | "
        f"Resolution: {w}x{h} px"
    )
    cv2.putText(img, info_txt, (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 240, 200), 1, cv2.LINE_AA)

    return img


def extract_rectified_board(
    cam_frame: np.ndarray,
    board_center_mm: Tuple[float, float],
    board_angle_deg: float,
    H_t2c: np.ndarray,
    output_size: int = 800,
    scene: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract the 8x8 playing area rectified to output_size x output_size pixels."""
    rad = math.radians(board_angle_deg)
    R_b = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]], dtype=np.float64)

    half_play = ((scene['board_size_mm'] - 32.0) / 2.0) if scene is not None else 144.0
    center_canvas = scene['board_center_canvas_mm'] if scene is not None else board_center_mm
    corners_play_local = np.array([
        [-half_play, -half_play],
        [ half_play, -half_play],
        [ half_play,  half_play],
        [-half_play,  half_play],
    ], dtype=np.float64)
    corners_play_table = (R_b @ corners_play_local.T).T + np.array(center_canvas, dtype=np.float64)

    corners_h = np.hstack([corners_play_table, np.ones((4, 1))])
    corners_cam = (H_t2c @ corners_h.T).T
    corners_cam_2d = corners_cam[:, :2] / corners_cam[:, 2:]

    dst_play = np.array([
        [0.0, 0.0],
        [float(output_size), 0.0],
        [float(output_size), float(output_size)],
        [0.0, float(output_size)],
    ], dtype=np.float32)

    H_cam_to_play = cv2.getPerspectiveTransform(corners_cam_2d.astype(np.float32), dst_play)
    rectified_800 = cv2.warpPerspective(cam_frame, H_cam_to_play, (output_size, output_size))
    return rectified_800, H_cam_to_play


def render_stage_02_rectified_board_segmentation(
    rectified_800: np.ndarray,
    case_info: Dict[str, Any],
) -> np.ndarray:
    """Stage 2: 800x800 rectified board with fine grid, algebraic labels
    a1..h8, detected pieces with ArUco IDs, and computed move vector."""
    annotated = rectified_800.copy()
    sq_px = 100

    # 1. Dividing grid lines
    for i in range(1, 8):
        pos = i * sq_px
        cv2.line(annotated, (pos, 0), (pos, 800), (40, 40, 40), 1, cv2.LINE_AA)
        cv2.line(annotated, (0, pos), (800, pos), (40, 40, 40), 1, cv2.LINE_AA)

    # 2. Highlight move squares
    uci_move = case_info['uci_move']
    from_sq = uci_move[:2]
    to_sq = uci_move[2:4]

    from_c = FILES.index(from_sq[0])
    from_r = 8 - int(from_sq[1])
    to_c = FILES.index(to_sq[0])
    to_r = 8 - int(to_sq[1])

    # Translucent overlay for origin and destination
    overlay = annotated.copy()
    # Origin: Bright magenta
    cv2.rectangle(
        overlay,
        (from_c * sq_px + 2, from_r * sq_px + 2),
        ((from_c + 1) * sq_px - 2, (from_r + 1) * sq_px - 2),
        (255, 0, 200),
        -1
    )
    # Destination: Emerald green if empty, orange if capture
    dest_col = (0, 140, 255) if case_info['is_capture'] else (0, 235, 100)
    cv2.rectangle(
        overlay,
        (to_c * sq_px + 2, to_r * sq_px + 2),
        ((to_c + 1) * sq_px - 2, (to_r + 1) * sq_px - 2),
        dest_col,
        -1
    )
    cv2.addWeighted(overlay, 0.35, annotated, 0.65, 0, annotated)

    # 3. Draw fiducial pieces
    pieces = case_info['pieces']
    for sq, p_data in pieces.items():
        c = FILES.index(sq[0])
        r = 8 - int(sq[1])
        cx = c * sq_px + sq_px // 2
        cy = r * sq_px + sq_px // 2

        # Piece circle
        p_col = (245, 245, 245) if p_data['color'] == 'white' else (35, 35, 35)
        border_col = (0, 0, 0) if p_data['color'] == 'white' else (200, 200, 200)
        cv2.circle(annotated, (cx, cy), 22, p_col, -1, cv2.LINE_AA)
        cv2.circle(annotated, (cx, cy), 22, border_col, 2, cv2.LINE_AA)

        # Piece symbol and ArUco ID
        tag = f"{p_data['type']}#{p_data['aruco_id']}"
        txt_col = (0, 0, 0) if p_data['color'] == 'white' else (255, 255, 255)
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.putText(annotated, tag, (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, txt_col, 1, cv2.LINE_AA)

    # 4. Move arrow from origin to destination
    p1 = (from_c * sq_px + sq_px // 2, from_r * sq_px + sq_px // 2)
    p2 = (to_c * sq_px + sq_px // 2, to_r * sq_px + sq_px // 2)
    cv2.arrowedLine(annotated, p1, p2, (0, 255, 255), 4, tipLength=0.2, line_type=cv2.LINE_AA)

    # 5. Square labels (a..h at the bottom, 1..8 on the left)
    for c_idx, f_char in enumerate(FILES):
        cv2.putText(annotated, f_char, (c_idx * sq_px + 45, 792), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    for r_idx, r_num in enumerate(reversed(RANKS)):
        cv2.putText(annotated, str(r_num), (8, r_idx * sq_px + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # Top banner
    banner = annotated.copy()
    cv2.rectangle(banner, (0, 0), (800, 42), (20, 24, 30), -1)
    cv2.addWeighted(banner, 0.9, annotated, 0.1, 0, annotated)
    act_str = f"CAPTURE & REMOVAL ({uci_move})" if case_info['is_capture'] else f"SIMPLE MOVE ({uci_move})"
    cv2.putText(
        annotated,
        f"STAGE 2: SEGMENTED 800x800 BOARD — {act_str}",
        (15, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (0, 255, 200),
        2,
        cv2.LINE_AA
    )
    return annotated


def render_stage_03_occupancy_digital_twin(
    rectified_800: np.ndarray,
    case_info: Dict[str, Any],
) -> np.ndarray:
    """Stage 3: Unified 2x2 dashboard:
    - Rectified view with masks.
    - 8x8 occupancy heatmap (Magma).
    - 8x8 matrix of detected ArUco IDs.
    - Digital board with chess piece glyphs matching FEN."""
    pieces = case_info['pieces']

    # Build board_state
    grid = [['.'] * 8 for _ in range(8)]
    aruco_grid = [[None] * 8 for _ in range(8)]
    occ_mat = np.zeros((8, 8), dtype=bool)
    is_w_mat = np.zeros((8, 8), dtype=bool)
    score_mat = np.full((8, 8), 0.04, dtype=np.float32)

    for sq, p_data in pieces.items():
        c = FILES.index(sq[0])
        r = 8 - int(sq[1])
        grid[r][c] = p_data['type']
        aruco_grid[r][c] = p_data['aruco_id']
        occ_mat[r, c] = True
        is_w = (p_data['color'] == 'white')
        is_w_mat[r, c] = is_w
        score_mat[r, c] = 0.96

    board_state = {
        'grid': grid,
        'aruco_id_grid': aruco_grid,
        'fen': case_info['fen'],
        'detected_count': len(pieces),
    }

    piece_mask = np.zeros((800, 800), dtype=np.uint8)
    for sq in pieces:
        c = FILES.index(sq[0])
        r = 8 - int(sq[1])
        cv2.circle(piece_mask, (c * 100 + 50, r * 100 + 50), 28, 255, -1)

    occ_result = OccupancyResult(
        occupied=occ_mat,
        score=score_mat,
        is_white=is_w_mat,
        piece_mask=piece_mask,
    )

    dashboard = render_aruco_board_dashboard(
        board_state=board_state,
        frame_id=case_info['id'],
        rectified_bgr=rectified_800,
        occupancy=occ_result,
        square_px=100,
    )
    return dashboard


def render_stage_04_table_metric_plane(
    scene: Dict[str, Any],
    calib: TableCalibrator,
    case_info: Dict[str, Any],
) -> np.ndarray:
    """Stage 4: Metric physical plane of the slotted table {T} (905 x 697 mm) with 40 mm slots,
    ABB IRB120 robot mount, nominal ArUcos, rotated board, and kinematic vector."""
    fig = Figure(figsize=(10.5, 8.0), dpi=120, facecolor='#0d1117')
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)
    ax.set_facecolor('#161b22')

    l_mm, w_mm = scene['canvas_size_mm']

    # 1. Draw slotted table canvas
    ax.imshow(
        cv2.cvtColor(scene['table_canvas'], cv2.COLOR_BGR2RGB),
        extent=[0, l_mm, w_mm, 0],
        alpha=0.92,
    )

    # 2. Draw rotated board outline
    corners_b = np.array(scene['corners_b_table_mm'])
    poly = patches.Polygon(corners_b, closed=True, fill=False, edgecolor='#00ffff', linewidth=2.5, linestyle='-')
    ax.add_patch(poly)

    # 3. Robot base (origin (0,0) of {B} in canvas coords = (150, 400))
    rb_x, rb_y = 150.0, 400.0
    ax.plot(rb_x, rb_y, marker='o', markersize=9, color='#ff0055', markeredgecolor='white', markeredgewidth=1.5)
    ax.annotate(
        f"Robot Base\n[0, 0] mm",
        (rb_x, rb_y),
        textcoords="offset points",
        xytext=(15, 12),
        color="#ff0055",
        fontsize=9,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="#21262d", ec="#ff0055", alpha=0.9),
    )

    # 4. Discard zone on the canvas
    disc_xb, disc_yb = config.DISCARD_ZONE_XYZ_MM[0], config.DISCARD_ZONE_XYZ_MM[1]
    discard_xt, discard_yt = disc_xb + 150.0, 400.0 - disc_yb
    ax.plot(discard_xt, discard_yt, marker='s', markersize=10, color='#ff7b72', markeredgecolor='white')
    ax.annotate(
        f"Discard Zone\n[{disc_xb:.0f}, {disc_yb:.0f}] mm",
        (discard_xt, discard_yt),
        textcoords="offset points",
        xytext=(15, -15),
        color="#ff7b72",
        fontsize=8.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="#21262d", ec="#ff7b72", alpha=0.9),
    )

    # 5. Motion vectors
    sq_table = scene['squares_table_mm']
    uci = case_info['uci_move']
    from_sq = uci[:2]
    to_sq = uci[2:4]

    p_from = sq_table[from_sq]
    p_to = sq_table[to_sq]

    if not case_info['is_capture']:
        # Simple move: bright yellow arrow
        arrow = patches.FancyArrowPatch(
            p_from, p_to,
            connectionstyle="arc3,rad=-0.12",
            arrowstyle="Simple,tail_width=2.5,head_width=8,head_length=8",
            color="#ffff00",
            zorder=6
        )
        ax.add_patch(arrow)
        ax.plot(p_from[0], p_from[1], 'o', color='#ff007f', markersize=7, zorder=7)
        ax.plot(p_to[0], p_to[1], 's', color='#00ff88', markersize=8, zorder=7)
        ax.annotate(f"Pick: {from_sq}\n[{p_from[0]:.1f}, {p_from[1]:.1f}]", p_from, xytext=(-20, -25), textcoords="offset points", color='#ff79c6', fontsize=8, fontweight='bold', bbox=dict(boxstyle="round,pad=0.2", fc="#161b22", ec="#ff79c6"))
        ax.annotate(f"Place: {to_sq}\n[{p_to[0]:.1f}, {p_to[1]:.1f}]", p_to, xytext=(15, 10), textcoords="offset points", color='#50fa7b', fontsize=8, fontweight='bold', bbox=dict(boxstyle="round,pad=0.2", fc="#161b22", ec="#50fa7b"))
    else:
        # Capture move:
        # Step 1: Remove e4 to discard zone
        arr_disc = patches.FancyArrowPatch(
            p_to, (discard_xt, discard_yt),
            connectionstyle="arc3,rad=0.2",
            arrowstyle="Simple,tail_width=2.0,head_width=7,head_length=7",
            color="#ff5555",
            linestyle="--",
            zorder=6
        )
        ax.add_patch(arr_disc)
        # Step 2: Move d5 to e4
        arr_mov = patches.FancyArrowPatch(
            p_from, p_to,
            connectionstyle="arc3,rad=-0.1",
            arrowstyle="Simple,tail_width=2.5,head_width=8,head_length=8",
            color="#ffff00",
            zorder=6
        )
        ax.add_patch(arr_mov)
        ax.plot(p_from[0], p_from[1], 'o', color='#ff007f', markersize=7, zorder=7)
        ax.plot(p_to[0], p_to[1], 'X', color='#ff5555', markersize=9, zorder=7)
        ax.annotate(f"1. Remove {to_sq}", p_to, xytext=(-35, -25), textcoords="offset points", color='#ff5555', fontsize=8, fontweight='bold', bbox=dict(boxstyle="round,pad=0.2", fc="#161b22", ec="#ff5555"))
        ax.annotate(f"2. Advance {from_sq}", p_from, xytext=(15, 12), textcoords="offset points", color='#ffff00', fontsize=8, fontweight='bold', bbox=dict(boxstyle="round,pad=0.2", fc="#161b22", ec="#ffff00"))

    # Annotations for fiducial ArUco corners measured in robot base frame
    for mid, (xb, yb) in config.get_robot_table_aruco_positions().items():
        cx, cy = xb + 150.0, 400.0 - yb
        ax.plot(cx, cy, 's', color='#00ff00', markersize=6)
        ax.text(cx + 8, cy + 12, f"ArUco {mid}", color='#00ff00', fontsize=7.5, fontweight='bold')

    ax.set_title(
        f"STAGE 4: SLOTTED TABLE METRIC PLANE {{T}} (905x697 mm)\n"
        f"Board Orientation: Yaw={case_info['angle_deg']:+.1f}° | Center=[{case_info['center_mm'][0]:.1f}, {case_info['center_mm'][1]:.1f}] mm",
        color='white',
        fontsize=11,
        fontweight='bold',
        pad=10
    )
    ax.set_xlabel("X_T Axis [mm] (Table Length: 905 mm)", color='white', fontsize=9.5)
    ax.set_ylabel("Y_T Axis [mm] (Table Width: 697 mm)", color='white', fontsize=9.5)
    ax.tick_params(colors='white')
    ax.set_xlim(0, l_mm)
    ax.set_ylim(w_mm, 0)
    ax.grid(color='#30363d', linestyle=':', linewidth=0.7)

    fig.tight_layout()
    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba())
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)


def render_stage_05_robot_workspace_and_payload(
    payload: Dict[str, Any],
    case_info: Dict[str, Any],
    calib: TableCalibrator,
    scene: Dict[str, Any],
) -> np.ndarray:
    """Stage 5: ABB IRB120 robot Cartesian workspace {B}:
    - Radial reach plot (r <= 580 mm) and XYZ kinematic positions.
    - Formatted card of the JSON payload sent via TCP to Windows."""
    fig = Figure(figsize=(15.0, 7.5), dpi=120, facecolor='#0d1117')
    canvas = FigureCanvasAgg(fig)
    axs = fig.subplots(1, 2)
    ax_robot, ax_json = axs[0], axs[1]

    ax_robot.set_facecolor('#161b22')
    ax_json.set_facecolor('#161b22')
    ax_robot.tick_params(colors='white')
    ax_json.tick_params(colors='white')

    # ==========================================================================
    # 1. Left Panel: Kinematics {B} and Reach Envelope
    # ==========================================================================
    # Concentric reach circles
    r_max = 580.0
    circle_max = patches.Circle((0, 0), r_max, fill=False, edgecolor='#ff5555', linewidth=2.0, linestyle='--', label='IRB120 Max Reach (580 mm)')
    circle_safe = patches.Circle((0, 0), 500.0, fill=True, facecolor='#238636', alpha=0.12, edgecolor='#3fb950', linewidth=1.2, linestyle=':', label='Safe Zone (500 mm)')
    ax_robot.add_patch(circle_max)
    ax_robot.add_patch(circle_safe)

    # Robot base
    ax_robot.plot(0, 0, marker='P', markersize=11, color='#00d2ff', label='Robot Base {B} (0, 0)')

    # Project board squares in {B}
    squares_rob = scene['squares_robot_mm']
    bx_list = [pt[0] for pt in squares_rob.values()]
    by_list = [pt[1] for pt in squares_rob.values()]
    ax_robot.scatter(bx_list, by_list, s=16, c='#79c0ff', alpha=0.6, label='Board Squares')

    # Plot motion points
    motions = payload.get('motions', [])
    for m in motions:
        m_idx = m['motion_index']
        m_type = m['motion_type']
        p_from = m['from_robot_xyz_mm']
        p_to = m['to_robot_xyz_mm']

        color = '#ff79c6' if m_type == 'eliminate' else '#ffff00'
        ax_robot.plot(p_from[0], p_from[1], marker='o', markersize=8, color=color)
        ax_robot.plot(p_to[0], p_to[1], marker='s', markersize=8, color=color)

        arr = patches.FancyArrowPatch(
            (p_from[0], p_from[1]), (p_to[0], p_to[1]),
            connectionstyle="arc3,rad=-0.15",
            arrowstyle="Simple,tail_width=2.0,head_width=7,head_length=7",
            color=color,
            zorder=7,
        )
        ax_robot.add_patch(arr)

        r_pick = math.hypot(p_from[0], p_from[1])
        r_place = math.hypot(p_to[0], p_to[1])

        ax_robot.annotate(
            f"M{m_idx} Pick ({m['from_square']})\n[{p_from[0]:.1f}, {p_from[1]:.1f}, {p_from[2]:.1f}]\nr={r_pick:.1f} mm",
            (p_from[0], p_from[1]),
            xytext=(-35, 12),
            textcoords="offset points",
            color='#ff79c6',
            fontsize=8,
            fontweight='bold',
            bbox=dict(boxstyle="round,pad=0.2", fc="#21262d", ec="#ff79c6", alpha=0.9),
        )
        ax_robot.annotate(
            f"M{m_idx} Place ({m['to_square']})\n[{p_to[0]:.1f}, {p_to[1]:.1f}, {p_to[2]:.1f}]\nr={r_place:.1f} mm",
            (p_to[0], p_to[1]),
            xytext=(15, -20),
            textcoords="offset points",
            color='#50fa7b',
            fontsize=8,
            fontweight='bold',
            bbox=dict(boxstyle="round,pad=0.2", fc="#21262d", ec="#50fa7b", alpha=0.9),
        )

    ax_robot.set_title(
        "Kinematics in Robot Space {B} (FlexPendant TCP)\n"
        "Workspace Envelope and Max Reach Check",
        color='white',
        fontsize=10.5,
        fontweight='bold',
        pad=8
    )
    ax_robot.set_xlabel("X_B [mm] (Forward)", color='white', fontsize=9)
    ax_robot.set_ylabel("Y_B [mm] (Lateral)", color='white', fontsize=9)
    ax_robot.set_xlim(-100, 650)
    ax_robot.set_ylim(-400, 400)
    ax_robot.grid(color='#30363d', linestyle=':', linewidth=0.7)
    ax_robot.legend(loc='lower left', facecolor='#21262d', edgecolor='#30363d', labelcolor='white', fontsize=8)

    # ==========================================================================
    # 2. Right Panel: JSON Payload sent to Windows
    # ==========================================================================
    ax_json.axis('off')
    json_text = json.dumps(payload, indent=2)

    ax_json.set_title(
        f"JSON Payload for Windows Bridge (TCP:5005)\n"
        f"Move: {payload['uci_move']} | Actions: {payload['num_motions']}",
        color='#58a6ff',
        fontsize=10.5,
        fontweight='bold',
        pad=8
    )

    # Render JSON text inside a terminal-style box
    ax_json.text(
        0.02, 0.98,
        json_text,
        transform=ax_json.transAxes,
        fontsize=8.0,
        fontfamily='monospace',
        color='#7ee787',
        verticalalignment='top',
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#0d1117", edgecolor="#30363d", linewidth=1.2)
    )

    fig.tight_layout()
    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba())
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)


def render_stage_06_pipeline_summary(
    img_cam: np.ndarray,
    img_rect: np.ndarray,
    img_twin: np.ndarray,
    img_table: np.ndarray,
    img_robot: np.ndarray,
    case_info: Dict[str, Any],
) -> np.ndarray:
    """Stage 6: Multi-stage panoramic summary integrating all stages into a
    single sheet for instant visualization."""
    # Resize all stages to consistent heights and widths
    # Row 1: Cam (640x360), Rectified (360x360), Twin (480x360) -> Total W = 1480
    target_h1 = 360
    cam_r = cv2.resize(img_cam, (int(img_cam.shape[1] * target_h1 / img_cam.shape[0]), target_h1))
    rect_r = cv2.resize(img_rect, (target_h1, target_h1))
    twin_r = cv2.resize(img_twin, (int(img_twin.shape[1] * target_h1 / img_twin.shape[0]), target_h1))
    row1 = np.hstack([cam_r, rect_r, twin_r])

    # Row 2: Table (520x420) + Robot/Payload (960x420) -> Total W = 1480
    total_w = row1.shape[1]
    target_h2 = 420
    tbl_w = int(total_w * 0.40)
    rob_w = total_w - tbl_w
    table_r = cv2.resize(img_table, (tbl_w, target_h2))
    robot_r = cv2.resize(img_robot, (rob_w, target_h2))
    row2 = np.hstack([table_r, robot_r])

    composite = np.vstack([row1, row2])

    # Add top header banner
    header_h = 45
    header = np.full((header_h, total_w, 3), (13, 17, 23), dtype=np.uint8)
    banner_txt = f"FULL PIPELINE FLOW SUMMARY CHESS_IRB120 — {case_info['name'].upper()}"
    cv2.putText(header, banner_txt, (20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 230, 255), 2, cv2.LINE_AA)
    final_sheet = np.vstack([header, composite])

    return final_sheet


# ==============================================================================
# PIPELINE RUNNER AND TEST SUITE
# ==============================================================================

def execute_pipeline_for_case(case_info: Dict[str, Any]) -> Dict[str, Any]:
    """Run the full pipeline for a synthetic case and save all per-stage images."""
    case_dir = RESULTS_BASE_DIR / case_info['id']
    case_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate synthetic scene
    scene = render_synthetic_table_scene(
        board_center_mm=case_info['center_mm'],
        board_angle_deg=case_info['angle_deg'],
        pieces_setup=case_info['pieces'],
    )
    cam_frame = scene['cam_frame']

    # 2. Fiducial table calibration
    calib = TableCalibrator()
    calib_res = calib.calibrate_from_frame(cam_frame)
    assert calib_res['success'] is True, f"Failed to calibrate table in {case_info['id']}"

    # 3. Board rectification
    rectified_800, _ = extract_rectified_board(
        cam_frame=cam_frame,
        board_center_mm=case_info['center_mm'],
        board_angle_deg=case_info['angle_deg'],
        H_t2c=scene['H_t2c_groundtruth'],
        output_size=800,
        scene=scene,
    )

    # 4. Kinematic computation and Windows payload generation
    squares_cam = scene['squares_cam_raw_px']
    uci_move = case_info['uci_move']

    if not case_info['is_capture']:
        from_sq = uci_move[:2]
        to_sq = uci_move[2:4]
        p_from = squares_cam[from_sq]
        p_to = squares_cam[to_sq]
        p_data = case_info['pieces'][from_sq]

        xyz_from = calib.pixel_to_robot_mm(p_from[0], p_from[1], piece_height_mm=p_data['height_mm'])
        xyz_to = calib.pixel_to_robot_mm(p_to[0], p_to[1])

        payload = {
            'uci_move': uci_move,
            'is_capture': False,
            'num_motions': 1,
            'motions': [
                {
                    'motion_index': 1,
                    'motion_type': 'move',
                    'action_description': case_info['desc'],
                    'piece_name': p_data['name'],
                    'piece_type': p_data['type'],
                    'piece_color': p_data['color'],
                    'piece_height_mm': p_data['height_mm'],
                    'from_square': from_sq,
                    'to_square': to_sq,
                    'from_raw_px': p_from,
                    'to_raw_px': p_to,
                    'from_robot_xyz_mm': xyz_from,
                    'to_robot_xyz_mm': xyz_to,
                }
            ],
            'from_robot_xyz_mm': xyz_from,
            'to_robot_xyz_mm': xyz_to,
        }
    else:
        # Capture case: 2 motions
        from_sq = uci_move[:2]  # d5
        to_sq = uci_move[2:4]    # e4
        p_from = squares_cam[from_sq]
        p_to = squares_cam[to_sq]

        p_victim = case_info['pieces'][to_sq]
        p_attacker = case_info['pieces'][from_sq]

        xyz_victim_pick = calib.pixel_to_robot_mm(p_to[0], p_to[1], piece_height_mm=p_victim['height_mm'])
        xyz_discard = config.DISCARD_ZONE_XYZ_MM

        xyz_attacker_pick = calib.pixel_to_robot_mm(p_from[0], p_from[1], piece_height_mm=p_attacker['height_mm'])
        xyz_attacker_place = calib.pixel_to_robot_mm(p_to[0], p_to[1])

        payload = {
            'uci_move': uci_move,
            'is_capture': True,
            'num_motions': 2,
            'motions': [
                {
                    'motion_index': 1,
                    'motion_type': 'eliminate',
                    'action_description': f"Remove {p_victim['name']} from {to_sq} to discard zone",
                    'piece_name': p_victim['name'],
                    'piece_type': p_victim['type'],
                    'piece_color': p_victim['color'],
                    'piece_height_mm': p_victim['height_mm'],
                    'from_square': to_sq,
                    'to_square': 'discard',
                    'from_raw_px': p_to,
                    'to_raw_px': None,
                    'from_robot_xyz_mm': xyz_victim_pick,
                    'to_robot_xyz_mm': xyz_discard,
                },
                {
                    'motion_index': 2,
                    'motion_type': 'move',
                    'action_description': f"Move {p_attacker['name']} from {from_sq} to {to_sq}",
                    'piece_name': p_attacker['name'],
                    'piece_type': p_attacker['type'],
                    'piece_color': p_attacker['color'],
                    'piece_height_mm': p_attacker['height_mm'],
                    'from_square': from_sq,
                    'to_square': to_sq,
                    'from_raw_px': p_from,
                    'to_raw_px': p_to,
                    'from_robot_xyz_mm': xyz_attacker_pick,
                    'to_robot_xyz_mm': xyz_attacker_place,
                }
            ],
            'from_robot_xyz_mm': xyz_attacker_pick,
            'to_robot_xyz_mm': xyz_attacker_place,
        }

    # 5. Generate and save each stage image
    img_st1 = render_stage_01_cam_table_detection(scene, calib, case_info)
    img_st2 = render_stage_02_rectified_board_segmentation(rectified_800, case_info)
    img_st3 = render_stage_03_occupancy_digital_twin(rectified_800, case_info)
    img_st4 = render_stage_04_table_metric_plane(scene, calib, case_info)
    img_st5 = render_stage_05_robot_workspace_and_payload(payload, case_info, calib, scene)
    img_st6 = render_stage_06_pipeline_summary(img_st1, img_st2, img_st3, img_st4, img_st5, case_info)

    path_st1 = case_dir / '01_raw_camera_table_detection.png'
    path_st2 = case_dir / '02_rectified_board_segmentation.png'
    path_st3 = case_dir / '03_occupancy_digital_twin.png'
    path_st4 = case_dir / '04_table_metric_plane.png'
    path_st5 = case_dir / '05_robot_workspace_and_payload.png'
    path_st6 = case_dir / '06_pipeline_flow_summary.png'
    path_json = case_dir / 'pipeline_data.json'

    cv2.imwrite(str(path_st1), img_st1)
    cv2.imwrite(str(path_st2), img_st2)
    cv2.imwrite(str(path_st3), img_st3)
    cv2.imwrite(str(path_st4), img_st4)
    cv2.imwrite(str(path_st5), img_st5)
    cv2.imwrite(str(path_st6), img_st6)

    # Full JSON dump
    full_data = {
        'case_info': case_info,
        'calibration': {
            'detected_aruco_ids': sorted(list(calib.last_detected_corners_px.keys())),
            'rmse_mm': getattr(calib, 'calibration_rmse_mm', 0.0),
            'detected_corners_px': calib.last_detected_corners_px,
        },
        'payload': payload,
        'timestamp': datetime.now().isoformat(),
    }
    with open(path_json, 'w', encoding='utf-8') as f:
        json.dump(full_data, f, indent=2, ensure_ascii=False)

    # Also copy to the artifacts directory for direct access
    if ARTIFACTS_DIR.exists():
        art_case_dir = ARTIFACTS_DIR / 'stages' / case_info['id']
        art_case_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path_st1, art_case_dir / path_st1.name)
        shutil.copy2(path_st2, art_case_dir / path_st2.name)
        shutil.copy2(path_st3, art_case_dir / path_st3.name)
        shutil.copy2(path_st4, art_case_dir / path_st4.name)
        shutil.copy2(path_st5, art_case_dir / path_st5.name)
        shutil.copy2(path_st6, art_case_dir / path_st6.name)
        shutil.copy2(path_json, art_case_dir / path_json.name)

    return {
        'case_id': case_info['id'],
        'case_dir': case_dir,
        'payload': payload,
        'paths': [path_st1, path_st2, path_st3, path_st4, path_st5, path_st6, path_json],
    }


# ==============================================================================
# PYTEST TESTS
# ==============================================================================

@pytest.mark.parametrize("case_info", FLOW_CASES)
def test_generate_and_verify_flow_stages(case_info: Dict[str, Any]) -> None:
    """Run the flow stage generator for each case and verify that all images
    and JSON files are created properly and are non-empty."""
    res = execute_pipeline_for_case(case_info)
    assert res['case_dir'].exists(), f"Directory {res['case_dir']} does not exist"

    for p in res['paths']:
        assert p.exists(), f"Missing expected file: {p}"
        assert p.stat().st_size > 0, f"Generated file is empty: {p}"

    # Verify that if Windows Bridge is available, it accepts the generated payload
    if execute_robot_movements is not None:
        ok = execute_robot_movements(res['payload'], interactive=False, sim_delay=0.0)
        assert ok is True, f"Failed to validate case {case_info['id']} in Windows Bridge"


if __name__ == '__main__':
    print("[INFO] Running synthetic pipeline stage generation...")
    for c in FLOW_CASES:
        out = execute_pipeline_for_case(c)
        print(f" -> {c['name']} completed: {len(out['paths'])} files saved in {out['case_dir']}")
    print("[SUCCESS] All pipeline stages generated successfully.")
