"""
Robust 4x4 ArUco marker detector and optical 6x6 grid analyzer
(ported from aruco_vision_cv/utils/aruco_detector.py with OpenCV 4.6+ and 4.7+/5.0 compatibility,
outer-margin detection for tall pieces, and automatic association with `aruco_pieces_config.json`).
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from chess_irb120 import config
from chess_irb120.aruco_node.perspective import detect_bright_quadrilateral, order_points
from chess_irb120.aruco_node.piece_mapper import ArucoPieceMapper
from chess_irb120.board_node.geometry import BoardGeometry, order_quad


@dataclass
class DetectedMarker:
    """Represents a detected, rectified, classified ArUco marker associated with a chess piece."""

    id: int
    dictionary_name: str
    corners: np.ndarray                                  # (4, 2) [TL, TR, BR, BL] canonical orientation
    center: Tuple[float, float]
    orientation_deg: float
    perimeter: float
    warped_patch: Optional[np.ndarray] = None            # Canonical 6x6-cell BGR patch
    bit_matrix_4x4: Optional[np.ndarray] = None          # Extracted 4x4 binary matrix (0=black, 1=white)
    cell_scores_4x4: Optional[np.ndarray] = None         # Normalized intensities [0..1] per 4x4 cell
    matched_bit_matrix_4x4: Optional[np.ndarray] = None  # Ideal 4x4 dictionary matrix
    synthetic_marker: Optional[np.ndarray] = None        # Reference synthetic BGR marker
    hamming_distance: int = 0
    confidence: float = 1.0

    # Semantic chess piece fields (populated from aruco_pieces_config.json)
    piece_color: Optional[str] = None
    piece_type: Optional[str] = None
    fen_symbol: Optional[str] = None
    piece_short_code: Optional[str] = None
    start_square: Optional[str] = None
    piece_label: Optional[str] = None
    piece_glyph: Optional[str] = None
    board_square: Optional[str] = None
    piece_height_mm: Optional[float] = None
    base_center: Optional[Tuple[float, float]] = None
    center_raw: Optional[Tuple[float, float]] = None
    base_center_raw: Optional[Tuple[float, float]] = None


SUPPORTED_DICTIONARIES: Dict[str, int] = {
    'DICT_4X4_50': cv2.aruco.DICT_4X4_50,
    'DICT_4X4_100': cv2.aruco.DICT_4X4_100,
    'DICT_4X4_250': cv2.aruco.DICT_4X4_250,
    'DICT_5X5_50': cv2.aruco.DICT_5X5_50,
    'DICT_5X5_100': cv2.aruco.DICT_5X5_100,
    'DICT_5X5_250': cv2.aruco.DICT_5X5_250,
    'DICT_6X6_50': cv2.aruco.DICT_6X6_50,
    'DICT_6X6_250': cv2.aruco.DICT_6X6_250,
    'DICT_ARUCO_ORIGINAL': cv2.aruco.DICT_ARUCO_ORIGINAL,
}


def get_predefined_dictionary(dict_name: str):
    """Returns the OpenCV ArUco dictionary, compatible with both OpenCV 4.6 and 4.7+/5.0."""
    if dict_name not in SUPPORTED_DICTIONARIES:
        valid_keys = ', '.join(SUPPORTED_DICTIONARIES.keys())
        raise ValueError(f"Unknown ArUco dictionary '{dict_name}'. Valid options: {valid_keys}")
    dict_id = SUPPORTED_DICTIONARIES[dict_name]
    if hasattr(cv2.aruco, 'getPredefinedDictionary'):
        return cv2.aruco.getPredefinedDictionary(dict_id)
    return cv2.aruco.Dictionary_get(dict_id)


def _draw_aruco_marker_raw(aruco_dict, marker_id: int, side_pixels: int) -> np.ndarray:
    """Generates an ArUco marker bitmap supporting OpenCV 4.6 (`drawMarker`) and 4.7+ (`generateImageMarker`)."""
    if hasattr(cv2.aruco, 'generateImageMarker'):
        return cv2.aruco.generateImageMarker(aruco_dict, marker_id, side_pixels)
    return cv2.aruco.drawMarker(aruco_dict, marker_id, side_pixels)


def _create_detector_parameters():
    """Creates DetectorParameters compatible with OpenCV 4.6 and 4.7+."""
    if hasattr(cv2.aruco, 'DetectorParameters_create'):
        params = cv2.aruco.DetectorParameters_create()
    else:
        params = cv2.aruco.DetectorParameters()
    params.errorCorrectionRate = 1.0
    params.minMarkerPerimeterRate = 0.02
    return params


def _detect_markers_compat(gray: np.ndarray, dictionary, params):
    """Runs ArUco detection supporting both `ArucoDetector` (4.7+) and `detectMarkers` (4.6)."""
    if hasattr(cv2.aruco, 'ArucoDetector'):
        detector = cv2.aruco.ArucoDetector(dictionary, params)
        return detector.detectMarkers(gray)
    return cv2.aruco.detectMarkers(gray, dictionary, parameters=params)


def generate_synthetic_aruco_marker(
    marker_id: int,
    dictionary_name: str = config.ARUCO_DICT_NAME,
    canonical_size: int = config.ARUCO_CANONICAL_SIZE_PX,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generates the clean synthetic image of an ArUco marker (6x6 cells) and its inner 4x4 bit matrix."""
    aruco_dict = get_predefined_dictionary(dictionary_name)
    grid_6x6 = _draw_aruco_marker_raw(aruco_dict, marker_id, 6)
    bits_4x4 = (grid_6x6[1:5, 1:5] > 127).astype(np.uint8)
    synth_gray = cv2.resize(
        grid_6x6, (canonical_size, canonical_size), interpolation=cv2.INTER_NEAREST
    )
    synth_bgr = cv2.cvtColor(synth_gray, cv2.COLOR_GRAY2BGR)
    return synth_bgr, bits_4x4


def _calculate_orientation(corners: np.ndarray) -> float:
    """Computes the yaw angle in degrees from the marker center to the top-edge midpoint."""
    top_mid = (corners[0] + corners[1]) / 2.0
    center = np.mean(corners, axis=0)
    dx = top_mid[0] - center[0]
    dy = top_mid[1] - center[1]
    return float(np.degrees(np.arctan2(dy, dx)))


def extract_marker_candidates_from_roi(
    img_bgr: np.ndarray,
    roi_thresh_val: int = 178,
    min_marker_area: float = 150.0,
    max_marker_area: float = 650.0,
    max_aspect_ratio: float = 1.35,
    border_scale_compensation: float = 1.13,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Captures the bright region of interest (ROI) and segments all dark square candidates
    without relying on any spatial ordering. Refines the 4 outer corners via a local
    Lanczos4 + Otsu + morphology patch.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if len(img_bgr.shape) == 3 else img_bgr
    h_img, w_img = gray.shape[:2]

    ok, roi_quad = detect_bright_quadrilateral(
        img_bgr, min_area_ratio=0.03, thresh_val=roi_thresh_val
    )
    if not ok or roi_quad is None:
        roi_quad = np.float32([[0, 0], [w_img - 1, 0], [w_img - 1, h_img - 1], [0, h_img - 1]])

    mask = np.zeros_like(gray)
    cv2.fillPoly(mask, [roi_quad.astype(np.int32)], 255)
    mask_inner = cv2.erode(mask, np.ones((5, 5), np.uint8), iterations=1)

    th = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15
    )
    th = cv2.bitwise_and(th, mask_inner)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    raw_candidates = []
    for contour in cnts:
        area = cv2.contourArea(contour)
        rect = cv2.minAreaRect(contour)
        w_box, h_box = rect[1]
        if w_box > 0 and h_box > 0:
            aspect = max(w_box, h_box) / min(w_box, h_box)
            if min_marker_area < area < max_marker_area and aspect < max_aspect_ratio:
                raw_candidates.append((contour, rect))

    refined_quads: List[np.ndarray] = []
    local_size = 240
    dst_pts = np.float32([
        [0, 0],
        [local_size - 1, 0],
        [local_size - 1, local_size - 1],
        [0, local_size - 1],
    ])

    for _, rect in raw_candidates:
        box = order_points(cv2.boxPoints(rect))
        center = box.mean(axis=0)

        exp_box = center + (box - center) * 1.35
        m_roi = cv2.getPerspectiveTransform(exp_box, dst_pts)
        m_roi_inv = np.linalg.inv(m_roi)
        roi_patch = cv2.warpPerspective(
            gray, m_roi, (local_size, local_size), flags=cv2.INTER_LANCZOS4
        )

        _, roi_bin = cv2.threshold(roi_patch, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        roi_clean = cv2.morphologyEx(roi_bin, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        roi_closed = cv2.morphologyEx(roi_clean, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))

        sub_cnts, _ = cv2.findContours(roi_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not sub_cnts:
            refined_quads.append(box)
            continue

        best_sc = max(sub_cnts, key=cv2.contourArea)
        hull = cv2.convexHull(best_sc)
        peri = cv2.arcLength(hull, True)
        approx = cv2.approxPolyDP(hull, 0.03 * peri, True)
        if len(approx) == 4:
            local_quad = order_points(approx.reshape(4, 2))
        else:
            local_quad = order_points(cv2.boxPoints(cv2.minAreaRect(hull)))

        lq_center = local_quad.mean(axis=0)
        local_quad = lq_center + (local_quad - lq_center) * border_scale_compensation

        pts_h = np.hstack([local_quad, np.ones((4, 1), dtype=np.float32)])
        orig_quad = pts_h @ m_roi_inv.T
        orig_quad = (orig_quad[:, :2] / orig_quad[:, 2:3]).astype(np.float32)
        refined_quads.append(order_points(orig_quad))

    return refined_quads, roi_quad


def analyze_and_classify_marker_4x4(
    img_bgr: np.ndarray,
    marker_corners: np.ndarray,
    dictionary_name: str = config.ARUCO_DICT_NAME,
    max_dict_id: int = config.ARUCO_MAX_DICT_ID,
    canonical_size: int = config.ARUCO_CANONICAL_SIZE_PX,
    psf_deconv_weight: float = config.ARUCO_PSF_DECONV_WEIGHT,
    piece_mapper: Optional[ArucoPieceMapper] = None,
    exclude_ids: Optional[set] = None,
) -> DetectedMarker:
    """
    Rectifies a candidate marker to a canonical 6x6 view (1-cell black border + 4x4 bits),
    applies 2D Laplacian deconvolution, and classifies its ID and orientation against the dictionary.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if len(img_bgr.shape) == 3 else img_bgr
    cell_px = canonical_size // 6
    canonical_size = cell_px * 6

    ordered_corners = order_points(marker_corners)
    dst_pts = np.float32([
        [0, 0],
        [canonical_size - 1, 0],
        [canonical_size - 1, canonical_size - 1],
        [0, canonical_size - 1],
    ])

    homography = cv2.getPerspectiveTransform(ordered_corners, dst_pts)
    warped_gray = cv2.warpPerspective(
        gray, homography, (canonical_size, canonical_size), flags=cv2.INTER_LANCZOS4
    )

    margin = max(2, int(round(cell_px * 0.23)))
    grid_6x6 = np.zeros((6, 6), dtype=np.float32)
    for r in range(6):
        for c in range(6):
            y0 = r * cell_px + margin
            y1 = (r + 1) * cell_px - margin
            x0 = c * cell_px + margin
            x1 = (c + 1) * cell_px - margin
            grid_6x6[r, c] = float(np.mean(warped_gray[y0:y1, x0:x1]))

    border_samples = np.concatenate([
        grid_6x6[0, :], grid_6x6[5, :], grid_6x6[1:5, 0], grid_6x6[1:5, 5]
    ])
    border_black = float(np.median(border_samples))
    grid_clamped = grid_6x6.copy()
    grid_clamped[0, :] = border_black
    grid_clamped[5, :] = border_black
    grid_clamped[:, 0] = border_black
    grid_clamped[:, 5] = border_black

    deconv_4x4 = np.zeros((4, 4), dtype=np.float32)
    for r in range(1, 5):
        for c in range(1, 5):
            neighbors_sum = (
                grid_clamped[r - 1, c]
                + grid_clamped[r + 1, c]
                + grid_clamped[r, c - 1]
                + grid_clamped[r, c + 1]
            )
            deconv_4x4[r - 1, c - 1] = grid_clamped[r, c] - psf_deconv_weight * (
                neighbors_sum - 4.0 * grid_clamped[r, c]
            )

    c_min, c_max = float(np.min(deconv_4x4)), float(np.max(deconv_4x4))
    norm_4x4 = (deconv_4x4 - c_min) / (c_max - c_min + 1e-6)
    bits_4x4 = (norm_4x4 > 0.50).astype(np.uint8)

    aruco_dict = get_predefined_dictionary(dictionary_name)
    best_id = 0
    best_rot = 0
    best_l1 = 999.0
    best_ham = 99
    best_ref_bits = np.zeros((4, 4), dtype=np.uint8)

    for candidate_id in range(max_dict_id):
        if exclude_ids and candidate_id in exclude_ids:
            continue
        synth_6x6 = _draw_aruco_marker_raw(aruco_dict, candidate_id, 6)
        ref_bits = (synth_6x6[1:5, 1:5] > 127).astype(np.float32)

        for rot in range(4):
            ref_rot = np.rot90(ref_bits, -rot)
            l1_dist = float(np.mean(np.abs(norm_4x4 - ref_rot)))
            ham_dist = int(np.sum(bits_4x4 != ref_rot.astype(np.uint8)))
            if l1_dist < best_l1:
                best_l1 = l1_dist
                best_ham = ham_dist
                best_id = candidate_id
                best_rot = rot
                best_ref_bits = ref_bits.astype(np.uint8)

    canonical_corners = np.roll(ordered_corners, -best_rot, axis=0).astype(np.float32)
    m_canon = cv2.getPerspectiveTransform(canonical_corners, dst_pts)
    warped_canon_gray = cv2.warpPerspective(
        gray, m_canon, (canonical_size, canonical_size), flags=cv2.INTER_LANCZOS4
    )

    blur = cv2.GaussianBlur(warped_canon_gray, (0, 0), sigmaX=cell_px * 0.45)
    sharp_gray = cv2.addWeighted(warped_canon_gray, 2.2, blur, -1.2, 0)
    p_low, p_high = np.percentile(sharp_gray, (5, 95))
    norm_vis = np.clip(
        (sharp_gray.astype(np.float32) - p_low) * 255.0 / max(1.0, p_high - p_low),
        0,
        255,
    ).astype(np.uint8)
    warped_canon_bgr = cv2.cvtColor(norm_vis, cv2.COLOR_GRAY2BGR)

    canonical_bits_4x4 = np.rot90(bits_4x4, best_rot).astype(np.uint8)
    canonical_scores_4x4 = np.rot90(norm_4x4, best_rot).astype(np.float32)
    synth_bgr, _ = generate_synthetic_aruco_marker(
        best_id, dictionary_name=dictionary_name, canonical_size=canonical_size
    )

    center_pt = tuple(np.mean(canonical_corners, axis=0).tolist())
    perimeter = float(cv2.arcLength(canonical_corners, True))
    orientation = _calculate_orientation(canonical_corners)

    marker = DetectedMarker(
        id=best_id,
        dictionary_name=dictionary_name,
        corners=canonical_corners,
        center=(float(center_pt[0]), float(center_pt[1])),
        orientation_deg=orientation,
        perimeter=perimeter,
        warped_patch=warped_canon_bgr,
        bit_matrix_4x4=canonical_bits_4x4,
        cell_scores_4x4=canonical_scores_4x4,
        matched_bit_matrix_4x4=best_ref_bits,
        synthetic_marker=synth_bgr,
        hamming_distance=best_ham,
        confidence=round(max(0.0, 1.0 - best_l1), 4),
    )

    if piece_mapper is not None:
        piece_mapper.enrich_markers([marker])

    return marker


def detect_and_analyze_all_arucos(
    img_bgr: np.ndarray,
    dictionary_name: str = config.ARUCO_DICT_NAME,
    max_dict_id: int = config.ARUCO_MAX_DICT_ID,
    canonical_size: int = config.ARUCO_CANONICAL_SIZE_PX,
    sort_by_id: bool = True,
    piece_mapper: Optional[ArucoPieceMapper] = None,
) -> Tuple[List[DetectedMarker], np.ndarray]:
    """
    Full spatially order-independent pipeline:
    1. Detects the ROI and segments all candidate markers.
    2. Rectifies each marker to a canonical square (6x6 cells) and decodes it via 4x4 PSF.
    3. Maps each ID (0..31) to its chess piece using `ArucoPieceMapper`.
    """
    mapper = piece_mapper if piece_mapper is not None else ArucoPieceMapper()
    candidate_quads, roi_quad = extract_marker_candidates_from_roi(img_bgr)
    detected_markers: List[DetectedMarker] = []

    for quad in candidate_quads:
        marker = analyze_and_classify_marker_4x4(
            img_bgr=img_bgr,
            marker_corners=quad,
            dictionary_name=dictionary_name,
            max_dict_id=max_dict_id,
            canonical_size=canonical_size,
            piece_mapper=mapper,
        )
        detected_markers.append(marker)

    if sort_by_id:
        detected_markers.sort(key=lambda m: m.id)

    return detected_markers, roi_quad


class ArUcoDetectorPipeline:
    """
    Modular pipeline for `aruco_node`: supports 4x4 optical ROI detection with PSF,
    direct OpenCV detection, and outer-margin detection with white-zone recovery
    for boards with 32 tall cylindrical pieces.
    """

    def __init__(
        self,
        default_dictionary: str = config.ARUCO_DICT_NAME,
        corner_refinement: bool = True,
        piece_mapper: Optional[ArucoPieceMapper] = None,
    ) -> None:
        self.default_dict_name = default_dictionary
        self.piece_mapper = piece_mapper if piece_mapper is not None else ArucoPieceMapper()
        self.detector_params = _create_detector_parameters()
        if corner_refinement and hasattr(cv2.aruco, 'CORNER_REFINE_SUBPIX'):
            self.detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

    def detect_markers_opencv(
        self,
        img: np.ndarray,
        dictionary_name: Optional[str] = None,
    ) -> List[DetectedMarker]:
        """Direct detection using `cv2.aruco` with automatic piece association."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        d_name = dictionary_name or self.default_dict_name
        dictionary = get_predefined_dictionary(d_name)

        corners_list, ids, _ = _detect_markers_compat(gray, dictionary, self.detector_params)
        detected_list: List[DetectedMarker] = []
        if ids is None or len(ids) == 0:
            return detected_list

        for idx, marker_id in enumerate(ids.flatten()):
            corners = corners_list[idx].reshape(4, 2).astype(np.float32)
            center = tuple(np.mean(corners, axis=0).tolist())
            detected_list.append(
                DetectedMarker(
                    id=int(marker_id),
                    dictionary_name=d_name,
                    corners=corners,
                    center=(float(center[0]), float(center[1])),
                    orientation_deg=_calculate_orientation(corners),
                    perimeter=float(cv2.arcLength(corners, True)),
                )
            )
        return self.piece_mapper.enrich_markers(detected_list)

    def detect_markers_padded_board(
        self,
        padded_bgr: np.ndarray,
        roi_square_px: int = config.ARUCO_ROI_SQUARE_PX,
        margin_squares: float = config.ARUCO_MARGIN_SQUARES,
        target_square_px: int = config.SQUARE_SIZE_PX,
        occupied_matrix: Optional[np.ndarray] = None,
        nadir_px: Optional[Tuple[float, float]] = None,
        parallax_alpha: float = 0.0,
        dictionary_name: Optional[str] = None,
    ) -> List[DetectedMarker]:
        """
        Detects all ArUco markers on a rectified view with an outer margin
        (`margin_squares`), preventing marker clipping on tall pieces on ranks 1 and 8,
        and projects their coordinates into the canonical `8 * target_square_px` frame (e.g., 800x800).

        Additionally, for squares detected as occupied that do not yet have an assigned ArUco
        (e.g., stickers with a narrow white border on black pieces), isolates the achromatic
        white label on a clean canvas and recovers the marker via OpenCV + 4x4 PSF.
        """
        d_name = dictionary_name or self.default_dict_name
        dictionary = get_predefined_dictionary(d_name)
        gray = cv2.cvtColor(padded_bgr, cv2.COLOR_BGR2GRAY) if len(padded_bgr.shape) == 3 else padded_bgr

        params = _create_detector_parameters()
        params.errorCorrectionRate = 0.6
        params.minMarkerPerimeterRate = 0.015
        params.maxMarkerPerimeterRate = 0.25
        params.adaptiveThreshWinSizeMin = 3
        params.adaptiveThreshWinSizeMax = 53
        params.adaptiveThreshWinSizeStep = 6
        if hasattr(cv2.aruco, 'CORNER_REFINE_SUBPIX'):
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

        found_corners: Dict[int, Tuple[np.ndarray, float]] = {}
        clahe_gray = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)

        min_perim = 0.65 * target_square_px
        max_perim = 2.60 * target_square_px

        for img_variant in (gray, clahe_gray):
            c_list, ids, _ = _detect_markers_compat(img_variant, dictionary, params)
            if ids is None:
                continue
            for idx, raw_id in enumerate(ids.flatten()):
                mid = int(raw_id)
                if not (0 <= mid < config.ARUCO_MAX_DICT_ID) or mid in found_corners:
                    continue
                c_roi = c_list[idx].reshape(4, 2).astype(np.float32)
                c_canon = ((c_roi / float(roi_square_px)) - margin_squares) * float(target_square_px)
                perim = float(cv2.arcLength(c_canon, True))
                if min_perim <= perim <= max_perim:
                    found_corners[mid] = (c_canon, 1.0)

        # Targeted recovery on occupied squares without a marker (stickers with a narrow border)
        if occupied_matrix is not None and len(padded_bgr.shape) == 3:
            occ_arr = np.asarray(occupied_matrix, dtype=bool)
            nx, ny = nadir_px if nadir_px is not None else (4.0 * target_square_px, 4.0 * target_square_px)
            alpha = parallax_alpha if parallax_alpha > 0.0 else 0.0

            assigned_rc = set()
            for c_canon, _ in found_corners.values():
                tx, ty = c_canon.mean(axis=0)
                bx = tx - alpha * (tx - nx)
                by = ty - alpha * (ty - ny)
                assigned_rc.add((
                    min(7, max(0, int(by // target_square_px))),
                    min(7, max(0, int(bx // target_square_px))),
                ))

            def _is_duplicate_location(cand_corners: np.ndarray) -> bool:
                cx_c, cy_c = cand_corners.mean(axis=0)
                min_sep = 0.55 * float(target_square_px)
                for ex_corners, _ in found_corners.values():
                    ex_x, ex_y = ex_corners.mean(axis=0)
                    if float(np.hypot(cx_c - ex_x, cy_c - ex_y)) < min_sep:
                        return True
                return False

            hsv_pad = cv2.cvtColor(padded_bgr, cv2.COLOR_BGR2HSV)
            achromatic = gray.copy()
            achromatic[hsv_pad[..., 1] >= 55] = 0

            local_params = _create_detector_parameters()
            local_params.errorCorrectionRate = 0.6
            local_params.minMarkerPerimeterRate = 0.20
            if hasattr(cv2.aruco, 'CORNER_REFINE_SUBPIX'):
                local_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

            patch_side = 200
            pad_white = 30
            dst_quad = np.array(
                [
                    [pad_white, pad_white],
                    [pad_white + patch_side - 1, pad_white],
                    [pad_white + patch_side - 1, pad_white + patch_side - 1],
                    [pad_white, pad_white + patch_side - 1],
                ],
                dtype=np.float32,
            )

            # Pass 2A: strict OpenCV (0 errors); 2B: OpenCV ECC; 2C: collision-free 4x4 PSF
            for stage in ('strict_cv', 'ecc_cv', 'psf'):
                local_params.errorCorrectionRate = 0.15 if stage == 'strict_cv' else 0.60
                for r_idx in range(8):
                    for c_idx in range(8):
                        if not occ_arr[r_idx, c_idx] or (r_idx, c_idx) in assigned_rc:
                            continue
                        bx_c = (c_idx + 0.5) * float(target_square_px)
                        by_c = (r_idx + 0.5) * float(target_square_px)
                        denom = max(0.5, 1.0 - alpha)
                        tx_e = nx + (bx_c - nx) / denom
                        ty_e = ny + (by_c - ny) / denom
                        px_e = int(round((tx_e / float(target_square_px) + margin_squares) * roi_square_px))
                        py_e = int(round((ty_e / float(target_square_px) + margin_squares) * roi_square_px))

                        half_w = int(0.65 * roi_square_px)
                        x0 = max(0, px_e - half_w)
                        x1 = min(gray.shape[1], px_e + half_w)
                        y0 = max(0, py_e - half_w)
                        y1 = min(gray.shape[0], py_e + half_w)
                        roi_bgr = padded_bgr[y0:y1, x0:x1]
                        roi_gray = gray[y0:y1, x0:x1]
                        roi_achrom = achromatic[y0:y1, x0:x1]
                        if roi_gray.size == 0:
                            continue

                        solved = False
                        for src_bin_input in (roi_achrom, roi_gray):
                            if solved:
                                break
                            for t_val in (150, 0, 130, 170):
                                if solved:
                                    break
                                thresh_flag = cv2.THRESH_BINARY + (cv2.THRESH_OTSU if t_val == 0 else 0)
                                _, b_bin = cv2.threshold(src_bin_input, t_val, 255, thresh_flag)
                                b_closed = cv2.morphologyEx(b_bin, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
                                cnts, _ = cv2.findContours(b_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                                hulls = [cv2.convexHull(cnt) for cnt in cnts]
                                for hull in sorted(hulls, key=cv2.contourArea, reverse=True):
                                    area = cv2.contourArea(hull)
                                    if not (0.12 * (roi_square_px ** 2) <= area <= 0.85 * (roi_square_px ** 2)):
                                        continue
                                    rect_m = cv2.minAreaRect(hull)
                                    wr, hr = rect_m[1]
                                    if min(wr, hr) < 10.0 or (max(wr, hr) / min(wr, hr)) > 1.40:
                                        continue
                                    approx = cv2.approxPolyDP(hull, 0.035 * cv2.arcLength(hull, True), True)
                                    white_q = (
                                        order_quad(approx.reshape(4, 2))
                                        if len(approx) == 4
                                        else order_quad(cv2.boxPoints(rect_m))
                                    )

                                    h_warp = cv2.getPerspectiveTransform(white_q, dst_quad)
                                    canvas_size = patch_side + 2 * pad_white
                                    patch = cv2.warpPerspective(
                                        roi_gray,
                                        h_warp,
                                        (canvas_size, canvas_size),
                                        flags=cv2.INTER_CUBIC,
                                        borderValue=255,
                                    )
                                    clean = np.full_like(patch, 255)
                                    clean[
                                        pad_white + 2 : pad_white + patch_side - 2,
                                        pad_white + 2 : pad_white + patch_side - 2,
                                    ] = patch[
                                        pad_white + 2 : pad_white + patch_side - 2,
                                        pad_white + 2 : pad_white + patch_side - 2,
                                    ]

                                    if stage != 'psf':
                                        cl_loc, il_loc, _ = _detect_markers_compat(clean, dictionary, local_params)
                                        if il_loc is not None and len(il_loc) > 0:
                                            mid = int(il_loc.flatten()[0])
                                            if 0 <= mid < config.ARUCO_MAX_DICT_ID and mid not in found_corners:
                                                pts_roi = cv2.perspectiveTransform(
                                                    cl_loc[0].reshape(4, 1, 2).astype(np.float64),
                                                    np.linalg.inv(h_warp),
                                                ).reshape(4, 2).astype(np.float32)
                                                pts_hi = pts_roi + np.array([x0, y0], dtype=np.float32)
                                                c_canon = ((pts_hi / float(roi_square_px)) - margin_squares) * float(target_square_px)
                                                if not _is_duplicate_location(c_canon):
                                                    found_corners[mid] = (c_canon, 0.98)
                                                    assigned_rc.add((r_idx, c_idx))
                                                    solved = True
                                                    break
                                    else:
                                        _, inv_b = cv2.threshold(clean, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
                                        icnts, _ = cv2.findContours(inv_b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                                        if icnts:
                                            ih = cv2.convexHull(max(icnts, key=cv2.contourArea))
                                            ia = cv2.approxPolyDP(ih, 0.035 * cv2.arcLength(ih, True), True)
                                            iq = (
                                                order_quad(ia.reshape(4, 2))
                                                if len(ia) == 4
                                                else order_quad(cv2.boxPoints(cv2.minAreaRect(ih)))
                                            )
                                            pts_roi = cv2.perspectiveTransform(
                                                iq.reshape(4, 1, 2).astype(np.float64),
                                                np.linalg.inv(h_warp),
                                            ).reshape(4, 2).astype(np.float32)
                                            pts_hi_cand = pts_roi + np.array([x0, y0], dtype=np.float32)
                                            c_canon_cand = ((pts_hi_cand / float(roi_square_px)) - margin_squares) * float(target_square_px)
                                            if _is_duplicate_location(c_canon_cand):
                                                continue
                                            m_psf = analyze_and_classify_marker_4x4(
                                                roi_bgr,
                                                pts_roi,
                                                dictionary_name=d_name,
                                                piece_mapper=self.piece_mapper,
                                                exclude_ids=set(found_corners.keys()),
                                            )
                                            if (
                                                m_psf.hamming_distance <= 1
                                                and m_psf.confidence >= 0.72
                                                and m_psf.id not in found_corners
                                            ):
                                                pts_hi = m_psf.corners + np.array([x0, y0], dtype=np.float32)
                                                c_canon = ((pts_hi / float(roi_square_px)) - margin_squares) * float(target_square_px)
                                                found_corners[m_psf.id] = (c_canon, m_psf.confidence)
                                                assigned_rc.add((r_idx, c_idx))
                                                solved = True
                                                break

        detected_list: List[DetectedMarker] = []
        for mid in sorted(found_corners.keys()):
            corners, conf = found_corners[mid]
            center = tuple(np.mean(corners, axis=0).tolist())
            detected_list.append(
                DetectedMarker(
                    id=mid,
                    dictionary_name=d_name,
                    corners=corners.astype(np.float32),
                    center=(float(center[0]), float(center[1])),
                    orientation_deg=_calculate_orientation(corners),
                    perimeter=float(cv2.arcLength(corners, True)),
                    confidence=conf,
                )
            )
        return self.piece_mapper.enrich_markers(detected_list)

    def detect_board_state_from_geometry(
        self,
        raw_bgr: np.ndarray,
        geom: BoardGeometry,
        occupied_matrix: Optional[np.ndarray] = None,
        square_px: int = config.SQUARE_SIZE_PX,
        roi_square_px: int = config.ARUCO_ROI_SQUARE_PX,
        margin_squares: float = config.ARUCO_MARGIN_SQUARES,
        auto_orient: bool = True,
        active_turn: str = 'w',
    ) -> Tuple[List[DetectedMarker], Dict, BoardGeometry]:
        """
        Runs the full `aruco_node` detection pipeline combining the raw image and the
        board geometry extracted by `board_node`:
        1. Aligns canonical orientation when >= 6 pieces are present on the board (`auto_orient`).
        2. Rectifies with an outer margin (`margin_squares`) to avoid clipping ArUcos on tall pieces.
        3. Detects all markers (global pass + white-zone recovery on occupied squares).
        4. Compensates for 3D radial parallax of tall pieces to map each ID to its base square.
        """
        oriented_geom = geom
        occ_aligned = (
            np.asarray(occupied_matrix, dtype=bool).copy()
            if occupied_matrix is not None
            else None
        )

        if auto_orient:
            raw_markers = self.detect_markers_opencv(raw_bgr)
            turns = self.piece_mapper.estimate_board_orientation(
                raw_markers, geom.outline(), default_turns=0
            )
            if turns % 4 != 0:
                oriented_geom = geom.rotate(turns)
                if occ_aligned is not None:
                    occ_aligned = np.rot90(occ_aligned, k=turns % 4)

        nadir_px, parallax_alpha = self.piece_mapper.estimate_parallax_params(
            oriented_geom, raw_bgr.shape[:2], square_px=square_px
        )
        board_span = float(8 * square_px)
        is_oblique_nadir = not (0.0 <= nadir_px[0] <= board_span and 0.0 <= nadir_px[1] <= board_span)
        effective_margin = max(margin_squares, 1.15) if is_oblique_nadir else margin_squares

        padded_bgr = oriented_geom.rectify(
            raw_bgr, square_px=roi_square_px, margin_squares=effective_margin
        )
        markers = self.detect_markers_padded_board(
            padded_bgr=padded_bgr,
            roi_square_px=roi_square_px,
            margin_squares=effective_margin,
            target_square_px=square_px,
            occupied_matrix=occ_aligned,
            nadir_px=nadir_px,
            parallax_alpha=parallax_alpha,
        )
        board_state = self.piece_mapper.markers_to_board_state(
            markers=markers,
            square_px=square_px,
            active_turn=active_turn,
            nadir_px=nadir_px,
            parallax_alpha=parallax_alpha,
            margin_px=effective_margin * float(square_px),
            geom=oriented_geom,
        )
        board_state['rotation_turns'] = int(oriented_geom.rotation)
        board_state['nadir_px'] = [round(nadir_px[0], 1), round(nadir_px[1], 1)]
        board_state['parallax_alpha'] = round(parallax_alpha, 4)
        board_state['board_to_image'] = oriented_geom.board_to_image.tolist()
        return markers, board_state, oriented_geom

    def detect_and_classify_roi_4x4(
        self,
        img_bgr: np.ndarray,
        max_dict_id: int = config.ARUCO_MAX_DICT_ID,
        canonical_size: int = config.ARUCO_CANONICAL_SIZE_PX,
    ) -> Tuple[List[DetectedMarker], np.ndarray]:
        """Runs the full ROI + Lanczos4 warp + 4x4 PSF deconvolution + piece-mapping pipeline."""
        return detect_and_analyze_all_arucos(
            img_bgr=img_bgr,
            dictionary_name=self.default_dict_name,
            max_dict_id=max_dict_id,
            canonical_size=canonical_size,
            piece_mapper=self.piece_mapper,
        )
