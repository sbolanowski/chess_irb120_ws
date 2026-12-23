"""
Unit and integration tests for TableCalibrator and ABB IRB 120 kinematics
(chess_irb120/test/test_table_calibrator.py)
"""

import json
import math
from pathlib import Path
import tempfile
import numpy as np
import pytest

from chess_irb120 import config
from chess_irb120.common.table_calibrator import TableCalibrator


def test_table_calibrator_robot_marker_positions() -> None:
    """Verify that the 4 table ArUcos (60, 61, 62, 63) are configured directly
    with their real Cartesian coordinates (X_B, Y_B) measured in robot base frame."""
    calib = TableCalibrator()

    assert calib.target_ids == [60, 61, 62, 63]
    positions = config.get_robot_table_aruco_positions()
    assert set(positions.keys()) == {60, 61, 62, 63}
    assert positions[60] == (config.ARUCO_60_ROBOT_X_MM, config.ARUCO_60_ROBOT_Y_MM)
    assert positions[61] == (config.ARUCO_61_ROBOT_X_MM, config.ARUCO_61_ROBOT_Y_MM)
    assert positions[62] == (config.ARUCO_62_ROBOT_X_MM, config.ARUCO_62_ROBOT_Y_MM)
    assert positions[63] == (config.ARUCO_63_ROBOT_X_MM, config.ARUCO_63_ROBOT_Y_MM)


def test_table_calibrator_homography_and_pixel_projection() -> None:
    """Verify direct computation of H_cam_to_robot homography from the 4 ArUcos (60..63)
    and bidirectional pixel <-> robot base coordinates (X, Y, Z) projection."""
    calib = TableCalibrator()

    # Synthetic camera centroids for the 4 ArUcos 60..63
    cam_centers = {
        60: [150.0, 150.0],
        61: [950.0, 150.0],
        62: [950.0, 750.0],
        63: [150.0, 750.0],
    }

    res = calib.calibrate_from_marker_centers(cam_centers)
    assert res['success'] is True
    assert res['rmse_mm'] < 1e-3
    assert calib.is_calibrated is True
    assert calib.H_cam_to_robot is not None
    assert calib.H_robot_to_cam is not None

    # Projection of the 4 ArUcos to their measured robot base coordinates
    expected_map = {
        60: (config.ARUCO_60_ROBOT_X_MM, config.ARUCO_60_ROBOT_Y_MM),
        61: (config.ARUCO_61_ROBOT_X_MM, config.ARUCO_61_ROBOT_Y_MM),
        62: (config.ARUCO_62_ROBOT_X_MM, config.ARUCO_62_ROBOT_Y_MM),
        63: (config.ARUCO_63_ROBOT_X_MM, config.ARUCO_63_ROBOT_Y_MM),
    }
    for mid, (u, v) in cam_centers.items():
        xb, yb, zb = calib.pixel_to_robot_mm(u, v)
        exp_x, exp_y = expected_map[mid]
        assert abs(xb - (exp_x + config.CALIBRATION_TRIM_X_MM)) < 0.05
        assert abs(yb - (exp_y + config.CALIBRATION_TRIM_Y_MM)) < 0.05
        assert abs(zb - (config.TABLE_Z_SURFACE_MM + config.CALIBRATION_TRIM_Z_MM)) < 0.05

        # Round-trip Robot -> Camera
        u_back, v_back = calib.robot_to_pixel_uv(xb, yb)
        assert abs(u_back - u) < 0.1
        assert abs(v_back - v) < 0.1


def test_table_calibrator_manual_trim_offset(monkeypatch) -> None:
    """Verify that CALIBRATION_TRIM_X_MM, CALIBRATION_TRIM_Y_MM, and CALIBRATION_TRIM_Z_MM
    are added directly to the calibration result."""
    calib = TableCalibrator()
    cam_centers = {
        60: [150.0, 150.0],
        61: [950.0, 150.0],
        62: [950.0, 750.0],
        63: [150.0, 750.0],
    }
    calib.calibrate_from_marker_centers(cam_centers)

    monkeypatch.setattr(config, 'CALIBRATION_TRIM_X_MM', 0.0)
    monkeypatch.setattr(config, 'CALIBRATION_TRIM_Y_MM', 0.0)
    monkeypatch.setattr(config, 'CALIBRATION_TRIM_Z_MM', 0.0)
    x0, y0, z0 = calib.pixel_to_robot_mm(550.0, 450.0)

    monkeypatch.setattr(config, 'CALIBRATION_TRIM_X_MM', -5.0)
    monkeypatch.setattr(config, 'CALIBRATION_TRIM_Y_MM', 3.0)
    monkeypatch.setattr(config, 'CALIBRATION_TRIM_Z_MM', 2.0)
    x1, y1, z1 = calib.pixel_to_robot_mm(550.0, 450.0)

    assert abs((x1 - x0) - (-5.0)) < 1e-4
    assert abs((y1 - y0) - 3.0) < 1e-4
    assert abs((z1 - z0) - 2.0) < 1e-4


def test_table_calibrator_piece_heights_and_reachability() -> None:
    """Verify that piece heights (pawn, queen, king, etc.) are applied to
    Z_pick and that the reachability envelope is enforced."""
    calib = TableCalibrator()

    cam_centers = {
        60: [100.0, 100.0],
        61: [900.0, 100.0],
        62: [900.0, 700.0],
        63: [100.0, 700.0],
    }
    calib.calibrate_from_marker_centers(cam_centers)

    # Pawn: height 133.0 mm -> Z_pick = TABLE_Z_SURFACE_MM + (133.0 / 2) + CALIBRATION_TRIM_Z_MM
    _, _, z_pawn = calib.pixel_to_robot_mm(500.0, 400.0, piece_height_mm=config.PIECE_HEIGHTS_MM['P'])
    expected_z_pawn = round(config.TABLE_Z_SURFACE_MM + (133.0 / 2.0) + config.CALIBRATION_TRIM_Z_MM, 2)
    assert abs(z_pawn - expected_z_pawn) < 0.05

    # King: height 157.0 mm -> Z_pick = TABLE_Z_SURFACE_MM + (157.0 / 2) + CALIBRATION_TRIM_Z_MM
    _, _, z_king = calib.pixel_to_robot_mm(500.0, 400.0, piece_height_mm=config.PIECE_HEIGHTS_MM['K'])
    expected_z_king = round(config.TABLE_Z_SURFACE_MM + (157.0 / 2.0) + config.CALIBRATION_TRIM_Z_MM, 2)
    assert abs(z_king - expected_z_king) < 0.05

    # Reachability
    assert calib.is_reachable(300.0, 100.0) is True  # radius sqrt(300^2 + 100^2) = 316.2 < 580
    assert calib.is_reachable(600.0, 600.0) is False  # radius sqrt(600^2 + 600^2) = 848.5 > 580


def test_table_calibrator_serialization_and_disk_cache() -> None:
    """Verify dictionary export, import, and saving/loading a JSON file."""
    calib = TableCalibrator()
    cam_centers = {
        60: [100.0, 100.0],
        61: [900.0, 100.0],
        62: [900.0, 700.0],
        63: [100.0, 700.0],
    }
    calib.calibrate_from_marker_centers(cam_centers)

    d = calib.to_dict()
    assert d['is_calibrated'] is True
    assert 'robot_marker_positions_mm' in d
    assert 'h_cam_to_robot' in d

    with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        assert calib.save_calibration(tmp_path) is True
        calib2 = TableCalibrator()
        assert calib2.load_calibration(tmp_path) is True
        assert calib2.is_calibrated is True
        assert np.allclose(calib.H_cam_to_robot, calib2.H_cam_to_robot)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def test_stockfish_to_irb120_xyz_enrichment_flow() -> None:
    """Simulate the full coordinate enrichment flow from Stockfish to irb120_node,
    converting webcam pixels into metric XYZ coordinates in ABB IRB 120 base frame (1 motion)."""
    calib = TableCalibrator()

    # Calibrate with the 4 ArUcos
    cam_centers = {
        60: [150.0, 150.0],
        61: [950.0, 150.0],
        62: [950.0, 750.0],
        63: [150.0, 750.0],
    }
    calib.calibrate_from_marker_centers(cam_centers)

    # Representative Stockfish payload for simple move e7 -> e5
    payload_simple = {
        'uci_move': 'e7e5',
        'is_capture': False,
        'num_motions': 1,
        'motions': [
            {
                'motion_index': 1,
                'motion_type': 'move',
                'action_description': 'Move Black Pawn from e7 to e5',
                'piece_name': 'Black Pawn',
                'piece_type': 'P',
                'piece_color': 'black',
                'piece_height_mm': 133.0,
                'aruco_id': 20,
                'from_square': 'e7',
                'to_square': 'e5',
                'from_raw_px': [512.4, 384.8],
                'to_raw_px': [515.0, 480.0],
            }
        ]
    }

    # Transformation performed by irb120_node
    motion = payload_simple['motions'][0]
    origin_xyz = calib.pixel_to_robot_mm(
        motion['from_raw_px'][0],
        motion['from_raw_px'][1],
        piece_height_mm=motion['piece_height_mm']
    )
    target_xyz = calib.pixel_to_robot_mm(
        motion['to_raw_px'][0],
        motion['to_raw_px'][1]
    )

    motion['from_robot_xyz_mm'] = origin_xyz
    motion['to_robot_xyz_mm'] = target_xyz

    assert motion['from_robot_xyz_mm'] is not None
    assert motion['to_robot_xyz_mm'] is not None
    assert len(motion['from_robot_xyz_mm']) == 3
    assert len(motion['to_robot_xyz_mm']) == 3
    assert motion['from_robot_xyz_mm'][2] == round(config.TABLE_Z_SURFACE_MM + (133.0 / 2.0) + config.CALIBRATION_TRIM_Z_MM, 2)
    assert calib.is_reachable(origin_xyz[0], origin_xyz[1]) is True
    assert calib.is_reachable(target_xyz[0], target_xyz[1]) is True


def test_stockfish_to_irb120_capture_two_motions_flow() -> None:
    """Simulate the capture flow: dictionary with 2 sub-motions enriched with XYZ
    (1: remove captured piece to discard zone, 2: move attacking piece)."""
    calib = TableCalibrator()

    cam_centers = {
        60: [150.0, 150.0],
        61: [950.0, 150.0],
        62: [950.0, 750.0],
        63: [150.0, 750.0],
    }
    calib.calibrate_from_marker_centers(cam_centers)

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
                'piece_height_mm': 133.0,
                'aruco_id': 12,
                'from_square': 'e4',
                'to_square': 'discard',
                'from_raw_px': [500.0, 450.0],
                'to_raw_px': None,
            },
            {
                'motion_index': 2,
                'motion_type': 'move',
                'action_description': 'Move Black Knight from d5 to e4',
                'piece_name': 'Black Knight',
                'piece_type': 'N',
                'piece_color': 'black',
                'piece_height_mm': 143.0,
                'aruco_id': 18,
                'from_square': 'd5',
                'to_square': 'e4',
                'from_raw_px': [420.0, 400.0],
                'to_raw_px': [500.0, 450.0],
            }
        ]
    }

    # Process motion 1: Removal to discard zone
    m1 = payload_capture['motions'][0]
    m1_orig_xyz = calib.pixel_to_robot_mm(m1['from_raw_px'][0], m1['from_raw_px'][1], piece_height_mm=m1['piece_height_mm'])
    m1_dest_xyz = config.DISCARD_ZONE_XYZ_MM
    m1['from_robot_xyz_mm'] = m1_orig_xyz
    m1['to_robot_xyz_mm'] = m1_dest_xyz

    # Process motion 2: Attack destination square
    m2 = payload_capture['motions'][1]
    m2_orig_xyz = calib.pixel_to_robot_mm(m2['from_raw_px'][0], m2['from_raw_px'][1], piece_height_mm=m2['piece_height_mm'])
    m2_dest_xyz = calib.pixel_to_robot_mm(m2['to_raw_px'][0], m2['to_raw_px'][1])
    m2['from_robot_xyz_mm'] = m2_orig_xyz
    m2['to_robot_xyz_mm'] = m2_dest_xyz

    assert len(payload_capture['motions']) == 2
    assert m1['motion_type'] == 'eliminate'
    assert m1['from_robot_xyz_mm'] is not None
    assert m1['to_robot_xyz_mm'] == (200.0, -250.0, 40.0)

    assert m2['motion_type'] == 'move'
    assert m2['from_robot_xyz_mm'] is not None
    assert m2['to_robot_xyz_mm'] is not None
    assert m2['from_robot_xyz_mm'][2] == round(config.TABLE_Z_SURFACE_MM + (143.0 / 2.0) + config.CALIBRATION_TRIM_Z_MM, 2)
