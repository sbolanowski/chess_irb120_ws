"""
Direct 4-ArUco Calibration Module to ABB IRB 120 Robot Base Frame
(chess_irb120/common/table_calibrator.py)

Directly links two reference frames via planar DLT homography:
1. Webcam Camera: Raw pixel coordinates (u, v)
2. ABB IRB 120 Robot Base Frame {B}: 3D Cartesian coordinates (X_B, Y_B, Z_B) in mm

Uses the 4 fiducial ArUco markers attached to the table (60, 61, 62, 63) whose
real (X_B, Y_B) mm coordinates are directly probed at each center with the robot
TCP from the FlexPendant in `config.py` / `.env`.
"""

import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import cv2.aruco as aruco
import numpy as np

from chess_irb120 import config


class TableCalibrator:
    """
    Direct metric calibrator Camera (u, v) -> ABB IRB 120 Robot Base (X_B, Y_B, Z_B)
    using 4 ArUco markers (60, 61, 62, 63) probed with the FlexPendant.
    """

    def __init__(self) -> None:
        # Configure ArUco dictionary (compatible with OpenCV 4.6 and 4.7+)
        dict_attr = getattr(aruco, config.TABLE_ARUCO_DICT, aruco.DICT_4X4_100)
        if hasattr(aruco, "getPredefinedDictionary"):
            self.dictionary = aruco.getPredefinedDictionary(dict_attr)
        else:
            self.dictionary = aruco.Dictionary_get(dict_attr)

        if hasattr(aruco, "DetectorParameters_create"):
            self.detector_params = aruco.DetectorParameters_create()
        else:
            self.detector_params = aruco.DetectorParameters()
        if hasattr(aruco, "CORNER_REFINE_SUBPIX"):
            self.detector_params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX

        if hasattr(aruco, "ArucoDetector"):
            self.detector = aruco.ArucoDetector(self.dictionary, self.detector_params)
        else:
            self.detector = None

        # Real (X_B, Y_B) mm coordinates measured in robot base frame for the 4 ArUcos (60..63)
        self.target_ids: List[int] = config.get_table_corner_ids()
        self.robot_marker_positions: Dict[int, Tuple[float, float]] = config.get_robot_table_aruco_positions()

        # Direct homography Camera <-> Robot Base Frame {B}
        self.H_cam_to_robot: Optional[np.ndarray] = None
        self.H_robot_to_cam: Optional[np.ndarray] = None
        self.last_detected_corners_px: Dict[int, List[float]] = {}
        self.is_calibrated: bool = False
        self.calibration_rmse_mm: float = 0.0
        self.calibration_timestamp: float = 0.0

        # Nominal downward vertical base quaternion (ABB IRB 120 FlexPendant)
        self.q_nominal_down = np.array([0.00036, 0.11603, 0.99325, 0.00000], dtype=np.float64)
        self.q_nominal_down /= np.linalg.norm(self.q_nominal_down)

        # Load persistent calibration from disk if it exists and matches current config
        if config.TABLE_CALIBRATION_CACHE_PATH.is_file():
            self.load_calibration(config.TABLE_CALIBRATION_CACHE_PATH)

    def detect_markers(self, frame: np.ndarray) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        """
        Detect fiducial markers in the image.
        Returns:
          - marker_corners: { id: 4x2 array }
          - marker_centers: { id: length-2 array [u, v] }
        """
        if self.detector is not None:
            corners, ids, _ = self.detector.detectMarkers(frame)
        else:
            corners, ids, _ = aruco.detectMarkers(frame, self.dictionary, parameters=self.detector_params)

        found_corners: Dict[int, np.ndarray] = {}
        found_centers: Dict[int, np.ndarray] = {}

        if ids is not None and len(ids) > 0:
            flat_ids = ids.flatten()
            for mid, c in zip(flat_ids, corners):
                c_sq = c[0]  # 4x2
                mid_int = int(mid)
                found_corners[mid_int] = c_sq
                found_centers[mid_int] = c_sq.mean(axis=0)

        return found_corners, found_centers

    def calibrate_from_marker_centers(
        self,
        centers_map: Dict[int, Union[Tuple[float, float], List[float], np.ndarray]]
    ) -> Dict[str, Any]:
        """
        Directly compute the homography H_cam_to_robot between the centroids (u, v) of the
        4 ArUcos (IDs 60, 61, 62, 63) and their real (X_B, Y_B) robot base coordinates.
        """
        self.robot_marker_positions = config.get_robot_table_aruco_positions()
        detected_table_ids = [mid for mid in self.target_ids if mid in centers_map]
        self.last_detected_corners_px = {
            mid: [float(centers_map[mid][0]), float(centers_map[mid][1])]
            for mid in detected_table_ids
        }

        if len(detected_table_ids) < 4:
            return {
                "success": False,
                "message": f"All 4 table ArUcos ({self.target_ids}) are required. Detected: {detected_table_ids}",
                "detected_ids": detected_table_ids,
                "missing_ids": [mid for mid in self.target_ids if mid not in detected_table_ids],
                "rmse_mm": None,
            }

        cam_pts = np.array([centers_map[mid] for mid in self.target_ids], dtype=np.float64)
        rob_pts = np.array([self.robot_marker_positions[mid] for mid in self.target_ids], dtype=np.float64)

        # Direct DLT homography (webcam pixel -> robot base X_B, Y_B mm)
        H_c2r, _ = cv2.findHomography(cam_pts, rob_pts, method=0)
        if H_c2r is None:
            return {
                "success": False,
                "message": "Numerical failure while solving the homography.",
                "detected_ids": detected_table_ids,
                "rmse_mm": None,
            }

        self.H_cam_to_robot = H_c2r
        self.H_robot_to_cam = np.linalg.inv(H_c2r)
        self.is_calibrated = True
        self.calibration_timestamp = time.time()

        # Compute residual RMSE directly in millimeters in robot base frame
        cam_h = np.hstack([cam_pts, np.ones((len(cam_pts), 1))])
        reproj = (H_c2r @ cam_h.T).T
        reproj_pts = reproj[:, :2] / reproj[:, 2:]
        self.calibration_rmse_mm = float(np.sqrt(np.mean(np.linalg.norm(reproj_pts - rob_pts, axis=1) ** 2)))

        return {
            "success": True,
            "message": "Direct camera -> robot calibration succeeded with all 4 ArUcos (60..63).",
            "detected_ids": detected_table_ids,
            "rmse_mm": round(self.calibration_rmse_mm, 4),
            "h_cam_to_robot": H_c2r.tolist(),
            "robot_marker_positions_mm": {str(k): list(v) for k, v in self.robot_marker_positions.items()},
        }

    def calibrate_from_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        """Detect the 4 table ArUcos (IDs 60..63) in the image and compute H_cam_to_robot."""
        _, centers_map = self.detect_markers(frame)
        return self.calibrate_from_marker_centers(centers_map)

    def set_homography_matrix(
        self,
        H_c2r: np.ndarray,
        rmse_mm: float = 0.0,
        corners_px: Optional[Dict[int, List[float]]] = None,
    ) -> None:
        """Directly set H_cam_to_robot and update its inverse H_robot_to_cam."""
        self.H_cam_to_robot = np.array(H_c2r, dtype=np.float64)
        self.H_robot_to_cam = np.linalg.inv(self.H_cam_to_robot)
        self.is_calibrated = True
        self.calibration_rmse_mm = float(rmse_mm)
        self.calibration_timestamp = time.time()
        if corners_px:
            self.last_detected_corners_px = corners_px

    def robot_to_pixel_uv(self, x_b: float, y_b: float) -> Tuple[float, float]:
        """Project robot base coordinates (X_B, Y_B) in mm to camera pixel (u, v)."""
        if not self.is_calibrated or self.H_robot_to_cam is None:
            raise RuntimeError("System is not calibrated yet. All 4 ArUcos (60..63) must be detected.")
        pt_b = np.array([
            x_b - config.CALIBRATION_TRIM_X_MM,
            y_b - config.CALIBRATION_TRIM_Y_MM,
            1.0,
        ], dtype=np.float64)
        mapped = self.H_robot_to_cam @ pt_b
        return float(mapped[0] / mapped[2]), float(mapped[1] / mapped[2])

    def pixel_to_robot_mm(
        self,
        u: float,
        v: float,
        delta_z_mm: Optional[float] = None,
        piece_height_mm: float = 0.0,
        target_z_mm: Optional[float] = None,
    ) -> Tuple[float, float, float]:
        """
        Direct transformation from webcam pixel coordinates (u, v) to the
        ABB IRB 120 robot base Cartesian frame (X_B, Y_B, Z_B) in mm.

        If target_z_mm is provided, it is used directly.
        If delta_z_mm is provided, Z = TABLE_Z_SURFACE_MM + delta_z_mm.
        Otherwise, Z_pick = TABLE_Z_SURFACE_MM + (piece_height_mm / 2.0).
        """
        if not self.is_calibrated or self.H_cam_to_robot is None:
            raise RuntimeError("System is not calibrated yet. All 4 ArUcos (60..63) must be detected.")

        pt_h = np.array([u, v, 1.0], dtype=np.float64)
        mapped = self.H_cam_to_robot @ pt_h
        x_b = float(mapped[0] / mapped[2]) + config.CALIBRATION_TRIM_X_MM
        y_b = float(mapped[1] / mapped[2]) + config.CALIBRATION_TRIM_Y_MM

        if target_z_mm is not None:
            dz = float(target_z_mm) - config.TABLE_Z_SURFACE_MM
        elif delta_z_mm is not None:
            dz = float(delta_z_mm)
        else:
            dz = piece_height_mm / 2.0 if piece_height_mm > 0 else 0.0

        z_b = config.TABLE_Z_SURFACE_MM + dz + config.CALIBRATION_TRIM_Z_MM
        return (round(x_b, 2), round(y_b, 2), round(z_b, 2))

    def is_reachable(self, x_b: float, y_b: float, max_reach_mm: float = 580.0) -> bool:
        """Check whether a Cartesian position lies within the IRB 120 reach envelope."""
        dist_radial_mm = math.hypot(x_b, y_b)
        return dist_radial_mm <= max_reach_mm

    def draw_calibration_overlay(
        self,
        frame: np.ndarray,
        last_target_px: Optional[Tuple[float, float]] = None,
    ) -> np.ndarray:
        """Draw detected ArUcos, calibrated workspace quad (60..63), and target reticle on the frame."""
        vis = frame.copy()
        corners_map, centers_map = self.detect_markers(vis)

        # 1. Draw all detected ArUco markers
        for mid, c_sq in corners_map.items():
            pts = c_sq.astype(np.int32).reshape((-1, 1, 2))
            is_table_corner = mid in self.target_ids
            color = (0, 255, 200) if is_table_corner else (255, 200, 0)
            cv2.polylines(vis, [pts], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)

            cx, cy = int(centers_map[mid][0]), int(centers_map[mid][1])
            cv2.circle(vis, (cx, cy), 4, color, -1)

            label = f"ID {mid}" + (" [ROBOT CAL]" if is_table_corner else "")
            cv2.putText(vis, label, (cx + 8, cy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

        # 2. Draw quadrilateral of the calibrated area defined by ArUcos 60..63
        if self.is_calibrated and self.H_robot_to_cam is not None:
            rob_corners_h = np.array([
                [self.robot_marker_positions[mid][0], self.robot_marker_positions[mid][1], 1.0]
                for mid in self.target_ids
            ], dtype=np.float64)
            cam_pts = (self.H_robot_to_cam @ rob_corners_h.T).T
            cam_pts_2d = (cam_pts[:, :2] / cam_pts[:, 2:]).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [cam_pts_2d], isClosed=True, color=(255, 120, 0), thickness=2, lineType=cv2.LINE_AA)

        # 3. Draw target crosshair
        if last_target_px is not None:
            cu, cv = int(last_target_px[0]), int(last_target_px[1])
            cv2.circle(vis, (cu, cv), 12, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.circle(vis, (cu, cv), 4, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.line(vis, (cu - 18, cv), (cu + 18, cv), (0, 0, 255), 1, cv2.LINE_AA)
            cv2.line(vis, (cu, cv - 18), (cu, cv + 18), (0, 0, 255), 1, cv2.LINE_AA)
            cv2.putText(vis, f"ROBOT TARGET ({cu}, {cv})", (cu + 14, cv + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2, cv2.LINE_AA)

        return vis

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the calibration state to a dictionary for JSON or ROS 2 messages."""
        return {
            "is_calibrated": self.is_calibrated,
            "rmse_mm": round(self.calibration_rmse_mm, 4) if self.is_calibrated else None,
            "timestamp": self.calibration_timestamp,
            "target_ids": self.target_ids,
            "detected_corners_px": self.last_detected_corners_px,
            "table_z_surface_mm": config.TABLE_Z_SURFACE_MM,
            "robot_marker_positions_mm": {str(k): [float(v[0]), float(v[1])] for k, v in self.robot_marker_positions.items()},
            "h_cam_to_robot": self.H_cam_to_robot.tolist() if self.H_cam_to_robot is not None else None,
        }

    def from_dict(self, data: Dict[str, Any]) -> bool:
        """Load calibration state from a JSON dictionary."""
        try:
            if not data.get("is_calibrated"):
                return False
            h_c2r = data.get("h_cam_to_robot")
            marker_pos = data.get("robot_marker_positions_mm")
            if h_c2r is not None and marker_pos is not None:
                rmse = float(data.get("rmse_mm") or 0.0)
                corners = data.get("detected_corners_px")
                self.set_homography_matrix(np.array(h_c2r, dtype=np.float64), rmse_mm=rmse, corners_px=corners)
                return True
        except Exception:
            pass
        return False

    def save_calibration(self, filepath: Union[str, Path]) -> bool:
        """Save current calibration state to a JSON file."""
        try:
            data = self.to_dict()
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2)
            return True
        except Exception:
            return False

    def load_calibration(self, filepath: Union[str, Path]) -> bool:
        """Load calibration state from a JSON file."""
        try:
            p = Path(filepath)
            if not p.is_file():
                return False
            with open(p, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return self.from_dict(data)
        except Exception:
            return False
