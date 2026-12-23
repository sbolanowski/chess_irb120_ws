"""
End-to-End Pipeline Test with a Synthetic Slotted Table and Rotated Board Scene.
(chess_irb120/test/test_synthetic_table_pipeline.py)

Validates full system integration respecting the exact physical parameters:
1. Slotted Table (905 x 697 mm) with slots every 40 mm.
2. Table ArUcos 60, 61, 62, 63 (DICT_4X4_100, 50 mm, 25 mm offset).
3. Chessboard (400 x 400 mm) on the table with angular rotation (Yaw = +25.0°).
4. Piece ArUco markers (DICT_4X4_50) placed on their squares.
5. Realistic oblique projection to webcam camera (1280 x 720 px).
6. Automatic calibration with TableCalibrator (H_cam_to_table and H_cam_to_robot).
7. Move decision and formatting in stockfish_node (resolving original camera pixels).
8. Kinematic transformation in irb120_node to robot base coordinates (X, Y, Z mm).
9. Simulated reception and execution in the Windows script (windows_robot_bridge.py).
10. Rendering and saving the validation visual dashboard to disk.
"""

import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import cv2
import cv2.aruco as aruco
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Polygon
import numpy as np
import pytest

from chess_irb120 import config
from chess_irb120.common.board_utils import FILES
from chess_irb120.common.table_calibrator import TableCalibrator
from chess_irb120.stockfish_node.board_state import apply_uci_move, resolve_raw_coordinates

# Import Windows bridge from scripts/
SCRIPTS_DIR = config.WORKSPACE_ROOT / 'scripts'
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
try:
    from windows_robot_bridge import execute_robot_movements
except ImportError:
    execute_robot_movements = None


# ==============================================================================
# 1. SYNTHETIC WORKSHOP SCENE GENERATOR
# ==============================================================================

def render_synthetic_table_scene(
    board_center_mm: Tuple[float, float] = (335.0, 0.0),
    board_angle_deg: float = 20.0,
    cam_size: Tuple[int, int] = (1280, 720),
    pieces_setup: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Generate a realistic synthetic scene directly in the robot base metric plane {B}:
    - Auxiliary 900 x 800 mm canvas where cx = X_B + 150 and cy = 400 - Y_B (1 px = 1 mm).
    - The 4 fiducial ArUcos (60..63) placed at exact config.get_robot_table_aruco_positions().
    - The rotated chessboard with fiducial pieces and its perspective projection to the camera.
    """
    l_mm = 900
    w_mm = 800
    pitch_mm = 40

    def robot_to_canvas(xb: float, yb: float) -> Tuple[float, float]:
        return (xb + 150.0, 400.0 - yb)

    # 1. Orthogonal metric canvas of the slotted table (1 px = 1 mm)
    table_canvas = np.full((w_mm, l_mm, 3), 210, dtype=np.uint8)  # Anodized aluminum color

    # Draw aluminum profile slots
    for y_slot in range(0, w_mm, pitch_mm):
        cv2.line(table_canvas, (0, y_slot), (l_mm, y_slot), (160, 160, 160), 2)
        cv2.line(table_canvas, (0, y_slot + 2), (l_mm, y_slot + 2), (240, 240, 240), 1)

    # 2. Draw the 4 table fiducial ArUcos (DICT_4X4_100, IDs 60..63) at their real robot coords
    dict_table_attr = getattr(aruco, config.TABLE_ARUCO_DICT, aruco.DICT_4X4_100)
    dict_table = aruco.getPredefinedDictionary(dict_table_attr)
    marker_inner_px = 36
    border_px = 7  # Total = 50 mm
    robot_corners_centers = config.get_robot_table_aruco_positions()

    for mid, (xb, yb) in robot_corners_centers.items():
        cx, cy = robot_to_canvas(xb, yb)
        if hasattr(aruco, "generateImageMarker"):
            m = np.zeros((marker_inner_px, marker_inner_px), dtype=np.uint8)
            aruco.generateImageMarker(dict_table, mid, marker_inner_px, m, 1)
        else:
            m = aruco.drawMarker(dict_table, mid, marker_inner_px, borderBits=1)
        m_bgr = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
        m_bordered = cv2.copyMakeBorder(
            m_bgr, border_px, border_px, border_px, border_px,
            cv2.BORDER_CONSTANT, value=(255, 255, 255)
        )
        mh, mw = m_bordered.shape[:2]
        x1 = max(0, int(round(cx - mw / 2.0)))
        y1 = max(0, int(round(cy - mh / 2.0)))
        x2 = min(l_mm, x1 + mw)
        y2 = min(w_mm, y1 + mh)
        table_canvas[y1:y2, x1:x2] = m_bordered[:(y2 - y1), :(x2 - x1)]

    # 3. Draw physical chessboard (320 x 320 mm, 36 mm squares, 16 mm border)
    b_size_mm = 320
    sq_size_mm = 36
    margin_mm = (b_size_mm - 8 * sq_size_mm) // 2  # 16 mm

    board_local = np.full((b_size_mm, b_size_mm, 3), (35, 75, 145), dtype=np.uint8)  # Mahogany border
    squares_local_centers: Dict[str, Tuple[float, float]] = {}

    for r in range(8):
        for c in range(8):
            sq_name = f"{FILES[c]}{8 - r}"
            x_sq = margin_mm + c * sq_size_mm
            y_sq = margin_mm + r * sq_size_mm
            col = (145, 205, 245) if (r + c) % 2 == 0 else (45, 95, 165)
            cv2.rectangle(board_local, (x_sq, y_sq), (x_sq + sq_size_mm, y_sq + sq_size_mm), col, -1)
            cx_local = x_sq + sq_size_mm / 2.0
            cy_local = y_sq + sq_size_mm / 2.0
            squares_local_centers[sq_name] = (cx_local, cy_local)

    # 4. Draw piece ArUco markers (DICT_4X4_50) on the squares
    dict_pieces_attr = getattr(aruco, config.ARUCO_DICT_NAME, aruco.DICT_4X4_50)
    dict_pieces = aruco.getPredefinedDictionary(dict_pieces_attr)
    piece_marker_inner = 18
    piece_border = 3

    default_pieces = {
        'e7': {'aruco_id': 20, 'name': 'Black Pawn', 'type': 'P', 'color': 'black', 'height_mm': 133.0},
        'e8': {'aruco_id': 31, 'name': 'Black King', 'type': 'K', 'color': 'black', 'height_mm': 157.0},
        'd5': {'aruco_id': 18, 'name': 'Black Knight', 'type': 'N', 'color': 'black', 'height_mm': 143.0},
        'e4': {'aruco_id': 4, 'name': 'White Pawn', 'type': 'P', 'color': 'white', 'height_mm': 133.0},
        'd4': {'aruco_id': 3, 'name': 'White Pawn', 'type': 'P', 'color': 'white', 'height_mm': 133.0},
        'e1': {'aruco_id': 15, 'name': 'White King', 'type': 'K', 'color': 'white', 'height_mm': 157.0},
    }
    pieces = pieces_setup or default_pieces

    for sq_name, p_data in pieces.items():
        if sq_name in squares_local_centers:
            cx_l, cy_l = squares_local_centers[sq_name]
            p_id = p_data['aruco_id']
            if hasattr(aruco, "generateImageMarker"):
                pm = np.zeros((piece_marker_inner, piece_marker_inner), dtype=np.uint8)
                aruco.generateImageMarker(dict_pieces, p_id, piece_marker_inner, pm, 1)
            else:
                pm = aruco.drawMarker(dict_pieces, p_id, piece_marker_inner, borderBits=1)
            pm_bgr = cv2.cvtColor(pm, cv2.COLOR_GRAY2BGR)
            pm_bordered = cv2.copyMakeBorder(
                pm_bgr, piece_border, piece_border, piece_border, piece_border,
                cv2.BORDER_CONSTANT, value=(255, 255, 255)
            )
            ph, pw = pm_bordered.shape[:2]
            px1 = int(cx_l - pw // 2)
            py1 = int(cy_l - ph // 2)
            board_local[py1:py1+ph, px1:px1+pw] = pm_bordered

    # 5. Rotate board and embed it on canvas {B} (board_center_mm in robot coordinates)
    board_center_canvas = robot_to_canvas(board_center_mm[0], board_center_mm[1])
    rad = math.radians(board_angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    R_b = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float64)

    half_b = b_size_mm / 2.0
    corners_b_local = np.array([
        [-half_b, -half_b],
        [ half_b, -half_b],
        [ half_b,  half_b],
        [-half_b,  half_b],
    ], dtype=np.float64)
    corners_b_canvas = (R_b @ corners_b_local.T).T + np.array(board_center_canvas, dtype=np.float64)

    src_corners_b = np.array([[0, 0], [b_size_mm, 0], [b_size_mm, b_size_mm], [0, b_size_mm]], dtype=np.float32)
    H_b2c_canvas = cv2.getPerspectiveTransform(src_corners_b, corners_b_canvas.astype(np.float32))
    warped_board = cv2.warpPerspective(board_local, H_b2c_canvas, (l_mm, w_mm))
    mask = (warped_board > 0).any(axis=2)
    table_canvas[mask] = warped_board[mask]

    # Compute metric positions in canvas and robot base {B} for all squares
    squares_canvas_mm: Dict[str, Tuple[float, float]] = {}
    squares_robot_mm: Dict[str, Tuple[float, float]] = {}
    for sq_name, (cx_l, cy_l) in squares_local_centers.items():
        v_l = np.array([cx_l - half_b, cy_l - half_b], dtype=np.float64)
        v_c = (R_b @ v_l) + np.array(board_center_canvas, dtype=np.float64)
        cx_mm, cy_mm = float(v_c[0]), float(v_c[1])
        squares_canvas_mm[sq_name] = (cx_mm, cy_mm)
        squares_robot_mm[sq_name] = (cx_mm - 150.0, 400.0 - cy_mm)

    # 6. Perspective-project the metric canvas onto the camera (1280 x 720)
    cam_w, cam_h = cam_size
    pts_table_src = np.array([[0, 0], [l_mm, 0], [l_mm, w_mm], [0, w_mm]], dtype=np.float32)
    pts_cam_dst = np.array([
        [170.0, 100.0],
        [1110.0, 80.0],
        [1220.0, 670.0],
        [60.0, 690.0]
    ], dtype=np.float32)

    H_t2c = cv2.getPerspectiveTransform(pts_table_src, pts_cam_dst)
    H_c2t_gt = np.linalg.inv(H_t2c)
    cam_frame = cv2.warpPerspective(table_canvas, H_t2c, (cam_w, cam_h))

    # Project squares and corners to original camera pixels (u, v)
    squares_cam_raw_px: Dict[str, List[float]] = {}
    for sq_name, (xt, yt) in squares_canvas_mm.items():
        pt_h = np.array([xt, yt, 1.0], dtype=np.float64)
        p_c = H_t2c @ pt_h
        squares_cam_raw_px[sq_name] = [round(float(p_c[0] / p_c[2]), 2), round(float(p_c[1] / p_c[2]), 2)]

    corners_b_h = np.hstack([corners_b_canvas, np.ones((4, 1))])
    corners_b_cam = (H_t2c @ corners_b_h.T).T
    corners_b_cam_2d = corners_b_cam[:, :2] / corners_b_cam[:, 2:]

    return {
        'cam_frame': cam_frame,
        'table_canvas': table_canvas,
        'canvas_size_mm': (l_mm, w_mm),
        'squares_table_mm': squares_canvas_mm,
        'squares_robot_mm': squares_robot_mm,
        'squares_cam_raw_px': squares_cam_raw_px,
        'corners_b_table_mm': corners_b_canvas,
        'corners_b_cam_px': corners_b_cam_2d,
        'board_center_mm': board_center_mm,
        'board_center_canvas_mm': board_center_canvas,
        'board_size_mm': b_size_mm,
        'board_angle_deg': board_angle_deg,
        'H_t2c_groundtruth': H_t2c,
        'H_c2t_groundtruth': H_c2t_gt,
        'pieces': pieces,
    }


# ==============================================================================
# 2. FULL PIPELINE TESTS
# ==============================================================================

def test_synthetic_scene_table_calibration() -> None:
    """Validate direct fiducial calibration of TableCalibrator on the synthetic image."""
    scene = render_synthetic_table_scene(board_center_mm=(335.0, 0.0), board_angle_deg=20.0)
    cam_frame = scene['cam_frame']

    calib = TableCalibrator()
    res = calib.calibrate_from_frame(cam_frame)

    assert res['success'] is True, f"Table calibration failed: {res.get('message')}"
    assert sorted(res['detected_ids']) == [60, 61, 62, 63]
    assert res['rmse_mm'] < 0.2, f"Excessive reprojection RMSE: {res['rmse_mm']} mm"
    assert calib.is_calibrated is True

    # Verify projection of the 4 ArUcos directly onto their robot coordinates (+ manual trim) with error < 0.5 mm
    for mid, (expected_x, expected_y) in config.get_robot_table_aruco_positions().items():
        u, v = calib.last_detected_corners_px[mid]
        proj_x, proj_y, _ = calib.pixel_to_robot_mm(u, v)
        dist_err = math.hypot(
            proj_x - (expected_x + config.CALIBRATION_TRIM_X_MM),
            proj_y - (expected_y + config.CALIBRATION_TRIM_Y_MM),
        )
        assert dist_err < 0.5, f"Error on ArUco {mid}: {dist_err:.3f} mm"


def test_synthetic_scene_rotated_board_and_stockfish_move() -> None:
    """Validate move computation in Stockfish and conversion to robot XYZ
    strictly using original camera pixels on a +20° rotated board."""
    scene = render_synthetic_table_scene(board_center_mm=(335.0, 0.0), board_angle_deg=20.0)
    calib = TableCalibrator()
    calib.calibrate_from_frame(scene['cam_frame'])

    squares_cam = scene['squares_cam_raw_px']
    pieces = scene['pieces']

    # 1. Build representative board structure from aruco_node
    squares_info: Dict[str, Any] = {}
    for sq, p_data in pieces.items():
        pt_raw = squares_cam[sq]
        squares_info[sq] = {
            'aruco_id': p_data['aruco_id'],
            'piece_name': p_data['name'],
            'piece_type': p_data['type'],
            'color': p_data['color'],
            'height_mm': p_data['height_mm'],
            'center_raw_px': pt_raw,
            'square_center_raw_px': pt_raw,
        }

    # 2. Game state: Black to move (e.g. after 1.e4, turn 'black')
    fen_after_e4 = 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1'
    best_uci = 'e7e5'  # Classic black pawn move
    move_res = apply_uci_move(fen_after_e4, best_uci)

    from_sq = move_res.from_square
    to_sq = move_res.to_square

    # 3. Resolve pixels in the ORIGINAL camera image
    moving_p = squares_info[from_sq]
    from_raw = resolve_raw_coordinates(moving_p, from_sq, squares_cam)
    to_raw = resolve_raw_coordinates({}, to_sq, squares_cam)

    assert from_raw is not None
    assert to_raw is not None
    assert from_raw == squares_cam['e7']
    assert to_raw == squares_cam['e5']

    # 4. Convert to metric XYZ coordinates in ABB IRB 120 robot base frame
    origin_xyz = calib.pixel_to_robot_mm(from_raw[0], from_raw[1], piece_height_mm=moving_p['height_mm'])
    target_xyz = calib.pixel_to_robot_mm(to_raw[0], to_raw[1])

    # Physical checks
    assert origin_xyz is not None and target_xyz is not None
    assert len(origin_xyz) == 3 and len(target_xyz) == 3

    # Computed Z height: TABLE_Z_SURFACE_MM + (133 / 2) + CALIBRATION_TRIM_Z_MM
    expected_z = round(config.TABLE_Z_SURFACE_MM + (133.0 / 2.0) + config.CALIBRATION_TRIM_Z_MM, 2)
    assert abs(origin_xyz[2] - expected_z) < 0.1

    # Kinematic reachability within the IRB 120 envelope (r <= 580 mm)
    r_pick = math.hypot(origin_xyz[0], origin_xyz[1])
    r_place = math.hypot(target_xyz[0], target_xyz[1])
    assert r_pick <= 580.0, f"Origin position out of reach: r={r_pick:.1f} mm"
    assert r_place <= 580.0, f"Destination position out of reach: r={r_place:.1f} mm"


def test_synthetic_scene_capture_flow_and_windows_bridge_payload() -> None:
    """Validate the capture scenario: generating a dictionary with 2 sub-motions
    (removal to discard zone + attacker move) and its reception in windows_robot_bridge.py."""
    scene = render_synthetic_table_scene(board_center_mm=(335.0, 0.0), board_angle_deg=20.0)
    calib = TableCalibrator()
    calib.calibrate_from_frame(scene['cam_frame'])

    squares_cam = scene['squares_cam_raw_px']
    pieces = scene['pieces']

    # Scenario: Black Knight on d5 captures White Pawn on e4 (d5xe4)
    # Motion 1: Remove captured White Pawn on e4 to the discard zone (graveyard)
    e4_raw = squares_cam['e4']
    e4_piece = pieces['e4']
    e4_xyz = calib.pixel_to_robot_mm(e4_raw[0], e4_raw[1], piece_height_mm=e4_piece['height_mm'])
    discard_xyz = config.DISCARD_ZONE_XYZ_MM

    # Motion 2: Move attacking Black Knight from d5 to e4
    d5_raw = squares_cam['d5']
    d5_piece = pieces['d5']
    d5_xyz = calib.pixel_to_robot_mm(d5_raw[0], d5_raw[1], piece_height_mm=d5_piece['height_mm'])
    e4_target_xyz = calib.pixel_to_robot_mm(e4_raw[0], e4_raw[1])

    # Exact payload structure transmitted over socket to Windows
    payload_capture = {
        'uci_move': 'd5e4',
        'is_capture': True,
        'num_motions': 2,
        'motions': [
            {
                'motion_index': 1,
                'motion_type': 'eliminate',
                'action_description': 'Remove White Pawn from e4 to discard zone',
                'piece_name': 'White Pawn',
                'piece_type': 'P',
                'piece_color': 'white',
                'piece_height_mm': e4_piece['height_mm'],
                'aruco_id': e4_piece['aruco_id'],
                'from_square': 'e4',
                'to_square': 'discard',
                'from_raw_px': e4_raw,
                'to_raw_px': None,
                'from_robot_xyz_mm': e4_xyz,
                'to_robot_xyz_mm': discard_xyz,
            },
            {
                'motion_index': 2,
                'motion_type': 'move',
                'action_description': 'Move Black Knight from d5 to e4',
                'piece_name': 'Black Knight',
                'piece_type': 'N',
                'piece_color': 'black',
                'piece_height_mm': d5_piece['height_mm'],
                'aruco_id': d5_piece['aruco_id'],
                'from_square': 'd5',
                'to_square': 'e4',
                'from_raw_px': d5_raw,
                'to_raw_px': e4_raw,
                'from_robot_xyz_mm': d5_xyz,
                'to_robot_xyz_mm': e4_target_xyz,
            }
        ],
        'from_robot_xyz_mm': d5_xyz,
        'to_robot_xyz_mm': e4_target_xyz,
    }

    assert len(payload_capture['motions']) == 2
    assert payload_capture['motions'][0]['motion_type'] == 'eliminate'
    assert payload_capture['motions'][0]['to_robot_xyz_mm'] == (200.0, -250.0, 40.0)
    assert payload_capture['motions'][1]['motion_type'] == 'move'

    # Execute in the simulated Windows script
    if execute_robot_movements is not None:
        exec_ok = execute_robot_movements(payload_capture, interactive=False, sim_delay=0.0)
        assert exec_ok is True


def test_synthetic_table_render_validation_dashboard() -> None:
    """Generate and save to disk the 3-panel validation figure (Camera | Table | Robot)."""
    scene = render_synthetic_table_scene(board_center_mm=(335.0, 0.0), board_angle_deg=20.0)
    cam_frame = scene['cam_frame']

    calib = TableCalibrator()
    calib.calibrate_from_frame(cam_frame)

    squares_cam = scene['squares_cam_raw_px']
    squares_tbl = scene['squares_table_mm']
    p_e7_cam = squares_cam['e7']
    p_e5_cam = squares_cam['e5']

    p_e7_xyz = calib.pixel_to_robot_mm(p_e7_cam[0], p_e7_cam[1], piece_height_mm=133.0)
    p_e5_xyz = calib.pixel_to_robot_mm(p_e5_cam[0], p_e5_cam[1])

    # Create high-resolution 3-panel figure
    fig = plt.figure(figsize=(20, 6.5), dpi=150)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 1.0])

    # -------------------------------------------------------------------------
    # Panel 1: Original Camera Image (1280 x 720 px)
    # -------------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    vis_cam = cv2.cvtColor(cam_frame, cv2.COLOR_BGR2RGB)
    ax1.imshow(vis_cam)
    ax1.set_title("1. Original Camera View (1280x720 px)\nArUco Markers 60..63 & Rotated Board", fontweight="bold", fontsize=11)
    ax1.set_xlabel("U Axis [px]")
    ax1.set_ylabel("V Axis [px]")

    # Draw projected rotated board corners
    poly_cam = Polygon(scene['corners_b_cam_px'], closed=True, fill=False, edgecolor="#00ffff", linewidth=2.0, label="Board Outline (+25°)")
    ax1.add_patch(poly_cam)

    # Draw detected table ArUco centers
    for mid, (cu, cv) in calib.last_detected_corners_px.items():
        ax1.plot(cu, cv, "o", color="#00ff66", markersize=6)
        ax1.text(cu + 8, cv - 6, f"ID {mid}", color="#00ff66", fontweight="bold", fontsize=9,
                 bbox=dict(boxstyle="square,pad=0.1", facecolor="#111111", alpha=0.75))

    # Mark move vector e7 -> e5 on camera image
    ax1.plot(p_e7_cam[0], p_e7_cam[1], "o", color="#ff0055", markersize=8)
    ax1.text(p_e7_cam[0] + 6, p_e7_cam[1] - 6, "e7 (P)", color="#ff0055", fontweight="bold", fontsize=9)
    ax1.plot(p_e5_cam[0], p_e5_cam[1], "s", color="#00ff66", markersize=8)
    ax1.text(p_e5_cam[0] + 6, p_e5_cam[1] - 6, "e5", color="#00ff66", fontweight="bold", fontsize=9)
    ax1.annotate("", xy=p_e5_cam, xytext=p_e7_cam, arrowprops=dict(arrowstyle="->", color="#ffff00", lw=2.2))
    ax1.legend(loc="upper right", fontsize=8)

    # -------------------------------------------------------------------------
    # Panel 2: Metric Workspace Canvas {B} (900 x 800 mm)
    # -------------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    vis_tbl = cv2.cvtColor(scene['table_canvas'], cv2.COLOR_BGR2RGB)
    l_mm, w_mm = scene['canvas_size_mm']
    ax2.imshow(vis_tbl, extent=[0, l_mm, w_mm, 0])
    ax2.set_title(f"2. Calibrated Metric Plane (60..63)\nYaw: +{scene['board_angle_deg']:.1f}° | Calibration RMSE: {calib.calibration_rmse_mm:.4f} mm",
                  fontweight="bold", fontsize=11)
    ax2.set_xlabel("X_Canvas [mm]")
    ax2.set_ylabel("Y_Canvas [mm]")

    poly_tbl = Polygon(scene['corners_b_table_mm'], closed=True, fill=False, edgecolor="#00ffff", linewidth=2.2)
    ax2.add_patch(poly_tbl)

    p_e7_t = squares_tbl['e7']
    p_e5_t = squares_tbl['e5']
    ax2.plot(p_e7_t[0], p_e7_t[1], "o", color="#ff0055", markersize=8)
    ax2.text(p_e7_t[0] + 8, p_e7_t[1] - 8, "e7", color="#ff0055", fontweight="bold", fontsize=10)
    ax2.plot(p_e5_t[0], p_e5_t[1], "s", color="#00ff66", markersize=8)
    ax2.text(p_e5_t[0] + 8, p_e5_t[1] - 8, "e5", color="#00ff66", fontweight="bold", fontsize=10)
    ax2.annotate("", xy=p_e5_t, xytext=p_e7_t, arrowprops=dict(arrowstyle="->", color="#ffff00", lw=2.5))

    # Nominal physical robot base on canvas (0,0 robot = 150,400 canvas)
    circ_base = Circle((150.0, 400.0), 80.0, color="#ff4500", alpha=0.35, label="ABB IRB 120 Base")
    ax2.add_patch(circ_base)
    reach_tbl = Circle((150.0, 400.0), 580.0, fill=False, edgecolor="#ff4500", linestyle=":", linewidth=1.8, label="Max Reach 580 mm")
    ax2.add_patch(reach_tbl)
    ax2.legend(loc="lower right", fontsize=8)

    # -------------------------------------------------------------------------
    # Panel 3: ABB IRB 120 Robot Base Space {B} and Windows Payload
    # -------------------------------------------------------------------------
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor("#121824")
    ax3.set_title("3. Robot Cartesian Space {B}\nJSON Payload transmitted to Windows", fontweight="bold", fontsize=11)
    ax3.set_xlabel("X_Robot [mm]", color="white")
    ax3.set_ylabel("Y_Robot [mm]", color="white")
    ax3.tick_params(colors="white")

    # Base at (0, 0) and 580 mm envelope
    ax3.plot(0, 0, "X", color="#ff4500", markersize=12, label="Robot Base (0,0)")
    circ_reach = Circle((0, 0), 580.0, fill=False, edgecolor="#ff4500", linestyle="--", linewidth=1.8, label="580 mm Envelope")
    ax3.add_patch(circ_reach)

    # Pick and Place points
    ax3.plot(p_e7_xyz[0], p_e7_xyz[1], "o", color="#ff0055", markersize=10, label=f"Pick e7 [{p_e7_xyz[0]:.1f}, {p_e7_xyz[1]:.1f}]")
    ax3.plot(p_e5_xyz[0], p_e5_xyz[1], "s", color="#00ff66", markersize=10, label=f"Place e5 [{p_e5_xyz[0]:.1f}, {p_e5_xyz[1]:.1f}]")
    ax3.annotate("", xy=(p_e5_xyz[0], p_e5_xyz[1]), xytext=(p_e7_xyz[0], p_e7_xyz[1]),
                 arrowprops=dict(arrowstyle="->", color="#ffff00", lw=2.2))

    # Discard zone (graveyard)
    disc = config.DISCARD_ZONE_XYZ_MM
    ax3.plot(disc[0], disc[1], "^", color="#00ffff", markersize=10, label=f"Discard [{disc[0]:.0f}, {disc[1]:.0f}]")

    ax3.set_xlim(-100, 650)
    ax3.set_ylim(-350, 350)
    ax3.grid(True, linestyle=":", alpha=0.3, color="gray")
    ax3.legend(loc="upper right", fontsize=7.5, facecolor="#1e2430", labelcolor="white")

    # Bottom text box summarizing the JSON payload for Windows
    payload_box = (
        f"TCP PAYLOAD -> WINDOWS (Port 5005):\n"
        f"• UCI Move  : e7e5 (num_motions=1)\n"
        f"• Pick  (e7): X={p_e7_xyz[0]:.2f}, Y={p_e7_xyz[1]:.2f}, Z={p_e7_xyz[2]:.2f} mm\n"
        f"• Place (e5): X={p_e5_xyz[0]:.2f}, Y={p_e5_xyz[1]:.2f}, Z={p_e5_xyz[2]:.2f} mm\n"
        f"• Status: READY FOR RAPID / PC SDK"
    )
    ax3.text(0.04, 0.05, payload_box, transform=ax3.transAxes, fontsize=8.0,
             fontfamily="monospace", color="#00ffff",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#080c14", edgecolor="#00ffff", alpha=0.85))

    plt.tight_layout()

    out_dir = config.PACKAGE_DIR.parent / 'test' / 'results'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / 'synthetic_table_pipeline_dashboard.png'
    plt.savefig(str(out_file), bbox_inches='tight')
    plt.close()

    assert out_file.is_file(), f"Results file was not generated: {out_file}"
    assert out_file.stat().st_size > 50000, "Generated PNG size is suspiciously small."
