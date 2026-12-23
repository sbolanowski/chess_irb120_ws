"""
Perspective adaptation and homography utilities for ArUco markers
(ported from aruco_vision_cv/utils/perspective.py).
"""

from typing import Optional, Tuple, Union

import cv2
import numpy as np


def order_points(pts: np.ndarray) -> np.ndarray:
    """Orders 4 vertices in canonical clockwise order: [TL, TR, BR, BL]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    rect = np.zeros((4, 2), dtype=np.float32)

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    return rect


def warp_perspective_quad(
    img: np.ndarray,
    pts: np.ndarray,
    output_size: Union[Tuple[int, int], int] = (600, 600),
) -> Tuple[np.ndarray, np.ndarray]:
    """Applies a projective transformation (warpPerspective) to a 4-point quadrilateral."""
    if isinstance(output_size, int):
        target_w, target_h = output_size, output_size
    else:
        target_w, target_h = output_size

    pts_ordered = order_points(pts)
    pts_dst = np.float32([
        [0, 0],
        [target_w - 1, 0],
        [target_w - 1, target_h - 1],
        [0, target_h - 1],
    ])

    homography = cv2.getPerspectiveTransform(pts_ordered, pts_dst)
    warped = cv2.warpPerspective(img, homography, (target_w, target_h), flags=cv2.INTER_LINEAR)
    return warped, homography


def extract_marker_roi_warped(
    img: np.ndarray,
    marker_corners: np.ndarray,
    margin_ratio: float = 0.25,
    canonical_size: int = 240,
) -> np.ndarray:
    """Extracts an individual marker with an outer margin and rectifies it into a canonical square."""
    corners = np.asarray(marker_corners, dtype=np.float32).reshape(4, 2)
    center = np.mean(corners, axis=0)
    expanded_corners = center + (corners - center) * (1.0 + margin_ratio)
    warped, _ = warp_perspective_quad(img, expanded_corners, output_size=canonical_size)
    return warped


def estimate_marker_tilt(corners: np.ndarray) -> dict:
    """Quantifies the projective tilt and trapezoidal distortion of a marker."""
    pts = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    d_top = float(np.linalg.norm(pts[1] - pts[0]))
    d_right = float(np.linalg.norm(pts[2] - pts[1]))
    d_bottom = float(np.linalg.norm(pts[2] - pts[3]))
    d_left = float(np.linalg.norm(pts[3] - pts[0]))

    avg_width = (d_top + d_bottom) / 2.0
    avg_height = (d_left + d_right) / 2.0
    aspect_ratio = avg_width / avg_height if avg_height > 0 else 1.0

    h_tilt_ratio = min(d_top, d_bottom) / max(d_top, d_bottom) if max(d_top, d_bottom) > 0 else 1.0
    v_tilt_ratio = min(d_left, d_right) / max(d_left, d_right) if max(d_left, d_right) > 0 else 1.0
    tilt_severity = 1.0 - min(h_tilt_ratio, v_tilt_ratio)

    return {
        'edge_lengths': (d_top, d_right, d_bottom, d_left),
        'aspect_ratio': aspect_ratio,
        'tilt_ratio_horizontal': h_tilt_ratio,
        'tilt_ratio_vertical': v_tilt_ratio,
        'tilt_severity': tilt_severity,
        'is_severely_tilted': tilt_severity > 0.15,
    }


def detect_bright_quadrilateral(
    img: np.ndarray,
    min_area_ratio: float = 0.05,
    max_area_ratio: float = 0.85,
    thresh_val: int = 170,
) -> Tuple[bool, Optional[np.ndarray]]:
    """Automatically detects the 4 outer corners of a bright flat surface (ROI sheet)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    h_img, w_img = gray.shape[:2]
    total_area = float(h_img * w_img)

    _, thresh = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)
    cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    valid_cnts = [
        c for c in cnts
        if (min_area_ratio * total_area) <= cv2.contourArea(c) <= (max_area_ratio * total_area)
    ]
    if not valid_cnts:
        return False, None

    c_best = max(valid_cnts, key=cv2.contourArea)
    peri = cv2.arcLength(c_best, True)
    approx = cv2.approxPolyDP(c_best, 0.03 * peri, True)
    if len(approx) == 4:
        return True, order_points(approx.reshape(4, 2))

    hull = cv2.convexHull(c_best)
    hull_peri = cv2.arcLength(hull, True)
    approx_hull = cv2.approxPolyDP(hull, 0.03 * hull_peri, True)
    if len(approx_hull) == 4:
        return True, order_points(approx_hull.reshape(4, 2))

    return False, None
