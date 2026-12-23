"""
Multi-Case Test Suite with Synthetic Laboratory Scenes.
(chess_irb120/test/test_synthetic_multi_cases.py)

Tests pipeline performance across an exhaustive suite of cases:
1. Case A: Centered Orthogonal Board (Yaw = 0.0°, center = [320, 350] mm).
2. Case B: Left-Tilted Board (Yaw = +20.0°, center = [320, 260] mm).
3. Case C: Right-Tilted Board (Yaw = -25.0°, center = [320, 420] mm) with Capture (2 sub-motions).
4. Case D: Optical Robustness against Gaussian Noise, Blur, and Illumination Variation.
5. Payload validation for the Windows Bridge (windows_robot_bridge.py).
6. Generation of the Multi-Case Graphical Comparison Panel saved to disk.
"""

import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Polygon
import numpy as np
import pytest

from chess_irb120 import config
from chess_irb120.common.table_calibrator import TableCalibrator
from chess_irb120.stockfish_node.board_state import apply_uci_move, resolve_raw_coordinates
from test_synthetic_table_pipeline import render_synthetic_table_scene

# Import Windows bridge from scripts/
SCRIPTS_DIR = config.WORKSPACE_ROOT / 'scripts'
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
try:
    from windows_robot_bridge import execute_robot_movements
except ImportError:
    execute_robot_movements = None


# ==============================================================================
# TEST CASE DEFINITIONS
# ==============================================================================

CASES_CONFIG = [
    {
        "id": "CASE_A",
        "name": "Case A: Orthogonal Centered (0.0°)",
        "center_mm": (335.0, 0.0),
        "angle_deg": 0.0,
        "uci_move": "e7e5",
        "is_capture": False,
        "desc": "Standard pawn opening e7 -> e5",
    },
    {
        "id": "CASE_B",
        "name": "Case B: Tilted Left (+20.0°)",
        "center_mm": (335.0, -45.0),
        "angle_deg": 20.0,
        "uci_move": "d7d5",
        "is_capture": False,
        "desc": "Queen's pawn d7 -> d5 on counter-clockwise rotated board",
    },
    {
        "id": "CASE_C",
        "name": "Case C: Tilted Right (-25.0°) with Capture",
        "center_mm": (335.0, 45.0),
        "angle_deg": -25.0,
        "uci_move": "d5e4",
        "is_capture": True,
        "desc": "Black knight on d5 captures white pawn on e4 (2 sub-motions)",
    },
]


def test_multi_case_table_calibrator_accuracy() -> None:
    """Verify that TableCalibrator directly solves H_cam_to_robot
    with sub-millimeter precision across all 3 board orientation cases."""
    for tc in CASES_CONFIG:
        scene = render_synthetic_table_scene(
            board_center_mm=tc["center_mm"],
            board_angle_deg=tc["angle_deg"]
        )
        calib = TableCalibrator()
        res = calib.calibrate_from_frame(scene['cam_frame'])

        assert res['success'] is True, f"Failed to calibrate in {tc['id']}"
        assert sorted(res['detected_ids']) == [60, 61, 62, 63]
        assert res['rmse_mm'] < 0.2, f"High RMSE in {tc['id']}: {res['rmse_mm']} mm"

        # Verify projection of the 4 fiducial corners directly into robot base {B} (+ manual trim)
        for mid, (exp_x, exp_y) in config.get_robot_table_aruco_positions().items():
            u, v = calib.last_detected_corners_px[mid]
            px, py, _ = calib.pixel_to_robot_mm(u, v)
            err = math.hypot(
                px - (exp_x + config.CALIBRATION_TRIM_X_MM),
                py - (exp_y + config.CALIBRATION_TRIM_Y_MM),
            )
            assert err < 0.5, f"Error on ArUco {mid} in {tc['id']}: {err:.3f} mm"


def test_multi_case_stockfish_and_irb120_reachability() -> None:
    """Verify that for each case (0°, +20°, -25°) the kinematic computation
    produces valid XYZ coordinates within the reach envelope (r <= 580 mm)."""
    for tc in CASES_CONFIG:
        scene = render_synthetic_table_scene(
            board_center_mm=tc["center_mm"],
            board_angle_deg=tc["angle_deg"]
        )
        calib = TableCalibrator()
        calib.calibrate_from_frame(scene['cam_frame'])

        squares_cam = scene['squares_cam_raw_px']
        pieces = scene['pieces']

        if not tc['is_capture']:
            # Simple 1-step move
            from_sq = tc['uci_move'][:2]
            to_sq = tc['uci_move'][2:4]

            p_from_cam = squares_cam.get(from_sq)
            p_to_cam = squares_cam.get(to_sq)
            assert p_from_cam is not None, f"Square {from_sq} not found in {tc['id']}"
            assert p_to_cam is not None, f"Square {to_sq} not found in {tc['id']}"

            h_p = float(pieces.get(from_sq, {}).get('height_mm', 133.0))
            xyz_pick = calib.pixel_to_robot_mm(p_from_cam[0], p_from_cam[1], piece_height_mm=h_p)
            xyz_place = calib.pixel_to_robot_mm(p_to_cam[0], p_to_cam[1])

            # Checks
            r_pick = math.hypot(xyz_pick[0], xyz_pick[1])
            r_place = math.hypot(xyz_place[0], xyz_place[1])

            assert r_pick <= 580.0, f"Pick out of reach in {tc['id']}: r={r_pick:.1f} mm"
            assert r_place <= 580.0, f"Place out of reach in {tc['id']}: r={r_place:.1f} mm"
            assert abs(xyz_pick[2] - round(config.TABLE_Z_SURFACE_MM + (h_p / 2.0) + config.CALIBRATION_TRIM_Z_MM, 2)) < 0.1

        else:
            # Capture case: 2 motions (removal + advance)
            e4_cam = squares_cam['e4']
            d5_cam = squares_cam['d5']

            xyz_e4_pick = calib.pixel_to_robot_mm(e4_cam[0], e4_cam[1], piece_height_mm=133.0)
            xyz_discard = config.DISCARD_ZONE_XYZ_MM

            xyz_d5_pick = calib.pixel_to_robot_mm(d5_cam[0], d5_cam[1], piece_height_mm=143.0)
            xyz_e4_place = calib.pixel_to_robot_mm(e4_cam[0], e4_cam[1])

            assert math.hypot(xyz_e4_pick[0], xyz_e4_pick[1]) <= 580.0
            assert math.hypot(xyz_d5_pick[0], xyz_d5_pick[1]) <= 580.0
            assert math.hypot(xyz_e4_place[0], xyz_e4_place[1]) <= 580.0
            assert xyz_discard == (200.0, -250.0, 40.0)


def test_optical_robustness_with_noise_and_degradation() -> None:
    """Subject the camera image to Gaussian noise, illumination degradation, and mild blur,
    verifying that fiducial detection and sub-millimeter precision are preserved."""
    scene = render_synthetic_table_scene(board_center_mm=(335.0, 0.0), board_angle_deg=0.0)
    raw = scene['cam_frame'].copy()

    # Inject Gaussian noise (std dev 7.0 px) and brightness attenuation
    np.random.seed(42)
    noise = np.random.normal(0, 7.0, raw.shape).astype(np.float32)
    degraded = np.clip(raw.astype(np.float32) * 0.88 + noise, 0, 255).astype(np.uint8)
    degraded = cv2.GaussianBlur(degraded, (3, 3), 0.6)

    calib = TableCalibrator()
    res = calib.calibrate_from_frame(degraded)

    assert res['success'] is True, "Calibration failed under optical noise."
    assert len(res['detected_ids']) == 4, f"Markers were lost: {res['detected_ids']}"
    assert res['rmse_mm'] < 0.25, f"Reprojection RMSE under noise: {res['rmse_mm']} mm"


def test_windows_bridge_execution_across_all_cases() -> None:
    """Verify that the Windows receiver script successfully processes the payloads
    generated for all 3 cases (simple and capture)."""
    if execute_robot_movements is None:
        pytest.skip("Module windows_robot_bridge not available for test.")

    for tc in CASES_CONFIG:
        scene = render_synthetic_table_scene(
            board_center_mm=tc["center_mm"],
            board_angle_deg=tc["angle_deg"]
        )
        calib = TableCalibrator()
        calib.calibrate_from_frame(scene['cam_frame'])
        squares_cam = scene['squares_cam_raw_px']

        if not tc['is_capture']:
            from_sq = tc['uci_move'][:2]
            to_sq = tc['uci_move'][2:4]
            p_from = squares_cam[from_sq]
            p_to = squares_cam[to_sq]

            xyz_from = calib.pixel_to_robot_mm(p_from[0], p_from[1], piece_height_mm=133.0)
            xyz_to = calib.pixel_to_robot_mm(p_to[0], p_to[1])

            payload = {
                'uci_move': tc['uci_move'],
                'is_capture': False,
                'num_motions': 1,
                'motions': [{
                    'motion_index': 1,
                    'motion_type': 'move',
                    'action_description': tc['desc'],
                    'piece_name': 'Black Pawn',
                    'piece_type': 'P',
                    'piece_color': 'black',
                    'piece_height_mm': 133.0,
                    'from_square': from_sq,
                    'to_square': to_sq,
                    'from_raw_px': p_from,
                    'to_raw_px': p_to,
                    'from_robot_xyz_mm': xyz_from,
                    'to_robot_xyz_mm': xyz_to,
                }],
                'from_robot_xyz_mm': xyz_from,
                'to_robot_xyz_mm': xyz_to,
            }
        else:
            e4_raw = squares_cam['e4']
            d5_raw = squares_cam['d5']
            xyz_e4 = calib.pixel_to_robot_mm(e4_raw[0], e4_raw[1], piece_height_mm=133.0)
            xyz_d5 = calib.pixel_to_robot_mm(d5_raw[0], d5_raw[1], piece_height_mm=143.0)
            xyz_e4_place = calib.pixel_to_robot_mm(e4_raw[0], e4_raw[1])

            payload = {
                'uci_move': 'd5e4',
                'is_capture': True,
                'num_motions': 2,
                'motions': [
                    {
                        'motion_index': 1,
                        'motion_type': 'eliminate',
                        'action_description': 'Remove White Pawn from e4',
                        'piece_name': 'White Pawn',
                        'piece_type': 'P',
                        'piece_color': 'white',
                        'piece_height_mm': 133.0,
                        'from_square': 'e4',
                        'to_square': 'discard',
                        'from_raw_px': e4_raw,
                        'to_raw_px': None,
                        'from_robot_xyz_mm': xyz_e4,
                        'to_robot_xyz_mm': config.DISCARD_ZONE_XYZ_MM,
                    },
                    {
                        'motion_index': 2,
                        'motion_type': 'move',
                        'action_description': 'Move Black Knight from d5 to e4',
                        'piece_name': 'Black Knight',
                        'piece_type': 'N',
                        'piece_color': 'black',
                        'piece_height_mm': 143.0,
                        'from_square': 'd5',
                        'to_square': 'e4',
                        'from_raw_px': d5_raw,
                        'to_raw_px': e4_raw,
                        'from_robot_xyz_mm': xyz_d5,
                        'to_robot_xyz_mm': xyz_e4_place,
                    }
                ],
                'from_robot_xyz_mm': xyz_d5,
                'to_robot_xyz_mm': xyz_e4_place,
            }

        ok = execute_robot_movements(payload, interactive=False, sim_delay=0.0)
        assert ok is True, f"Failed to execute {tc['id']} on Windows"


def test_render_multi_case_comparison_dashboard() -> None:
    """Generate a high-resolution comparison figure for all 3 cases (A, B, and C)
    showing the camera view, metric table, and robot space {B}."""
    fig, axes = plt.subplots(1, 3, figsize=(21, 6.5), dpi=150)
    fig.patch.set_facecolor("#0d1117")

    calib = TableCalibrator()

    for idx, (tc, ax) in enumerate(zip(CASES_CONFIG, axes)):
        scene = render_synthetic_table_scene(
            board_center_mm=tc["center_mm"],
            board_angle_deg=tc["angle_deg"]
        )
        calib.calibrate_from_frame(scene['cam_frame'])
        squares_cam = scene['squares_cam_raw_px']
        squares_tbl = scene['squares_table_mm']

        # Subplot background
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="white")

        # Draw metric table with rotated board
        vis_tbl = cv2.cvtColor(scene['table_canvas'], cv2.COLOR_BGR2RGB)
        l_mm, w_mm = scene['canvas_size_mm']
        ax.imshow(vis_tbl, extent=[0, l_mm, w_mm, 0])

        ax.set_title(
            f"{tc['name']}\nYaw: {tc['angle_deg']:+.1f}° | Center: [{tc['center_mm'][0]:.0f}, {tc['center_mm'][1]:.0f}] mm",
            color="white", fontweight="bold", fontsize=11
        )
        ax.set_xlabel("X_Canvas [mm]", color="white")
        if idx == 0:
            ax.set_ylabel("Y_Canvas [mm]", color="white")

        # Board outline polygon
        poly = Polygon(scene['corners_b_table_mm'], closed=True, fill=False, edgecolor="#00ffff", linewidth=2.0)
        ax.add_patch(poly)

        # Robot base (0,0 robot = 150,400 canvas) and 580 mm reach envelope
        base_t = (150.0, 400.0)
        c_base = Circle(base_t, 60.0, color="#ff4500", alpha=0.35)
        ax.add_patch(c_base)
        reach_c = Circle(base_t, 580.0, fill=False, edgecolor="#ff4500", linestyle=":", linewidth=1.5)
        ax.add_patch(reach_c)

        if not tc['is_capture']:
            from_sq = tc['uci_move'][:2]
            to_sq = tc['uci_move'][2:4]
            p_from_t = squares_tbl[from_sq]
            p_to_t = squares_tbl[to_sq]

            p_from_cam = squares_cam[from_sq]
            p_to_cam = squares_cam[to_sq]
            xyz_pick = calib.pixel_to_robot_mm(p_from_cam[0], p_from_cam[1], piece_height_mm=133.0)
            xyz_place = calib.pixel_to_robot_mm(p_to_cam[0], p_to_cam[1])

            ax.plot(p_from_t[0], p_from_t[1], "o", color="#ff0055", markersize=8)
            ax.text(p_from_t[0] + 8, p_from_t[1] - 8, f"{from_sq} (P)", color="#ff0055", fontweight="bold", fontsize=9)
            ax.plot(p_to_t[0], p_to_t[1], "s", color="#00ff66", markersize=8)
            ax.text(p_to_t[0] + 8, p_to_t[1] - 8, to_sq, color="#00ff66", fontweight="bold", fontsize=9)
            ax.annotate("", xy=p_to_t, xytext=p_from_t, arrowprops=dict(arrowstyle="->", color="#ffff00", lw=2.4))

            info_txt = (
                f"SIMPLE MOVE: {from_sq} -> {to_sq}\n"
                f"• Pick  [{from_sq}]: [{xyz_pick[0]:.1f}, {xyz_pick[1]:.1f}, {xyz_pick[2]:.1f}] mm\n"
                f"• Place [{to_sq}]: [{xyz_place[0]:.1f}, {xyz_place[1]:.1f}, {xyz_place[2]:.1f}] mm\n"
                f"• Reach: r={math.hypot(xyz_pick[0], xyz_pick[1]):.1f} mm <= 580 mm"
            )
        else:
            p_e4_t = squares_tbl['e4']
            p_d5_t = squares_tbl['d5']
            p_e4_cam = squares_cam['e4']
            p_d5_cam = squares_cam['d5']

            xyz_e4 = calib.pixel_to_robot_mm(p_e4_cam[0], p_e4_cam[1], piece_height_mm=133.0)
            xyz_d5 = calib.pixel_to_robot_mm(p_d5_cam[0], p_d5_cam[1], piece_height_mm=143.0)

            # Points e4 (captured) and d5 (attacker)
            ax.plot(p_e4_t[0], p_e4_t[1], "X", color="#ff3333", markersize=9)
            ax.text(p_e4_t[0] + 8, p_e4_t[1] - 8, "e4 (Captured)", color="#ff3333", fontweight="bold", fontsize=9)
            ax.plot(p_d5_t[0], p_d5_t[1], "o", color="#00ff66", markersize=8)
            ax.text(p_d5_t[0] + 8, p_d5_t[1] - 8, "d5 (Knight)", color="#00ff66", fontweight="bold", fontsize=9)
            ax.annotate("", xy=p_e4_t, xytext=p_d5_t, arrowprops=dict(arrowstyle="->", color="#ffff00", lw=2.4))

            info_txt = (
                f"CAPTURE MOVE: d5 x e4 (2 STEPS)\n"
                f"• Step 1: Remove Pawn e4 -> Discard\n"
                f"  e4=[{xyz_e4[0]:.1f}, {xyz_e4[1]:.1f}, {xyz_e4[2]:.1f}] mm\n"
                f"• Step 2: Move Knight d5 -> e4\n"
                f"  d5=[{xyz_d5[0]:.1f}, {xyz_d5[1]:.1f}, {xyz_d5[2]:.1f}] mm\n"
                f"• Discard: [{config.DISCARD_ZONE_XYZ_MM[0]:.0f}, {config.DISCARD_ZONE_XYZ_MM[1]:.0f}, {config.DISCARD_ZONE_XYZ_MM[2]:.0f}] mm"
            )

        ax.text(0.03, 0.04, info_txt, transform=ax.transAxes, fontsize=8.0,
                fontfamily="monospace", color="#00ffff",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#080c14", edgecolor="#00ffff", alpha=0.88))

        ax.set_xlim(30, l_mm - 30)
        ax.set_ylim(w_mm - 30, 30)

    plt.tight_layout()

    out_dir = config.PACKAGE_DIR.parent / 'test' / 'results'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / 'synthetic_multi_cases_comparison.png'
    plt.savefig(str(out_file), bbox_inches='tight')
    plt.close()

    assert out_file.is_file(), f"Results file was not generated: {out_file}"
    assert out_file.stat().st_size > 80000, "Generated PNG size is suspiciously small."
