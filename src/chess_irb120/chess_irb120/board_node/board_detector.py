"""
Classical and projective 8-DOF chessboard detection:
1. BoardQuadLocator: HSV wood segmentation with morphological bridging across piece rows,
   angular classification of convex-hull edges (discarding corner occlusion bevels),
   and robust L1 line regression per side.
2. GridFitter      : Projective fitting of the 9 equally spaced lines exclusively on wood-to-wood
   Sobel gradients across transverse strips, immune to cylindrical pieces and ArUco markers.
3. BoardDetector   : Facade with iterative projective refinement -> BoardGeometry.
"""

from typing import Optional, Tuple

import cv2
import numpy as np

from chess_irb120 import config
from chess_irb120.board_node.geometry import (
    BoardGeometry,
    expand_quad,
    homography_from_quad,
    order_quad,
)


def _intersect_segments_as_lines(
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    p4: np.ndarray,
) -> np.ndarray:
    """Intersects the line through (p1, p2) with the line through (p3, p4)."""
    d1 = p2 - p1
    d2 = p4 - p3
    mat = np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]], dtype=np.float64)
    rhs = np.array([p3[0] - p1[0], p3[1] - p1[1]], dtype=np.float64)
    t_param = np.linalg.solve(mat, rhs)[0]
    return (p1 + t_param * d1).astype(np.float32)


class BoardQuadLocator:
    """Locates the outer quadrilateral of the wooden board mat in raw image coordinates."""

    def locate(self, image_bgr: np.ndarray) -> Optional[np.ndarray]:
        board_wood, scale = self._segment_board_wood(image_bgr)
        if board_wood is None:
            return None

        ys, xs = np.nonzero(board_wood)
        if len(xs) < 100:
            return None

        all_pts = np.column_stack([xs, ys]).astype(np.float32)
        hull = cv2.convexHull(all_pts).reshape(-1, 2)
        if len(hull) < 4:
            return None

        rect = cv2.minAreaRect(hull)
        box = order_quad(cv2.boxPoints(rect))
        hull_center = hull.mean(axis=0)

        box_normals = []
        fallback_lines = []
        for i in range(4):
            p1, p2 = box[i], box[(i + 1) % 4]
            seg_dir = p2 - p1
            seg_dir = seg_dir / (np.linalg.norm(seg_dir) + 1e-6)
            normal = np.array([seg_dir[1], -seg_dir[0]], dtype=np.float32)
            if float(np.dot(normal, p1 - hull_center)) < 0.0:
                normal = -normal
            box_normals.append(normal)
            fallback_lines.append(
                np.array([seg_dir[0], seg_dir[1], p1[0], p1[1]], dtype=np.float32)
            )

        # Classify convex-hull segments by outward normal (< 22 degrees),
        # rejecting diagonal bevels at corners occluded by tall pieces.
        cos_tol = float(np.cos(np.radians(22.0)))
        side_pts = [[], [], [], []]
        n_hull = len(hull)
        for k in range(n_hull):
            pt_a = hull[k]
            pt_b = hull[(k + 1) % n_hull]
            seg = pt_b - pt_a
            seg_len = float(np.linalg.norm(seg))
            if seg_len < 3.0:
                continue
            seg_dir = seg / seg_len
            n_cand = np.array([seg_dir[1], -seg_dir[0]], dtype=np.float32)
            mid = 0.5 * (pt_a + pt_b)
            if float(np.dot(n_cand, mid - hull_center)) < 0.0:
                n_cand = -n_cand

            for side_idx in range(4):
                if float(np.dot(n_cand, box_normals[side_idx])) >= cos_tol:
                    n_samples = max(2, int(round(seg_len)))
                    ts = np.linspace(0.0, 1.0, n_samples, dtype=np.float32)[:, None]
                    dense = pt_a[None, :] * (1.0 - ts) + pt_b[None, :] * ts
                    side_pts[side_idx].append(dense)
                    break

        ext_cnts, _ = cv2.findContours(board_wood, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        ext_pts = (
            np.vstack(ext_cnts).reshape(-1, 2).astype(np.float32)
            if ext_cnts
            else hull.astype(np.float32)
        )

        fitted_lines = []
        for side_idx in range(4):
            if side_pts[side_idx]:
                h_pts = np.vstack(side_pts[side_idx])
                line = cv2.fitLine(h_pts, cv2.DIST_L1, 0, 0.01, 0.01).flatten()
                vx, vy, x0, y0 = line
                normal = np.array([-vy, vx], dtype=np.float32)
                dist = np.abs((ext_pts - np.array([x0, y0], dtype=np.float32)) @ normal)
                inliers = ext_pts[dist < 3.5]
                if len(inliers) >= 25:
                    line = cv2.fitLine(inliers, cv2.DIST_L1, 0, 0.01, 0.01).flatten()
                fitted_lines.append(line)
            else:
                fitted_lines.append(fallback_lines[side_idx])

        corners = []
        for i in range(4):
            vx1, vy1, x1, y1 = fitted_lines[(i - 1) % 4]
            vx2, vy2, x2, y2 = fitted_lines[i]
            mat_a = np.array([[vx1, -vx2], [vy1, -vy2]], dtype=np.float64)
            vec_b = np.array([x2 - x1, y2 - y1], dtype=np.float64)
            if abs(np.linalg.det(mat_a)) > 1e-4:
                t_param = np.linalg.solve(mat_a, vec_b)[0]
                pt = np.array([x1 + t_param * vx1, y1 + t_param * vy1], dtype=np.float32)
            else:
                pt = box[i]
            corners.append(pt)

        quad = np.array(corners, dtype=np.float32) / scale
        return order_quad(quad)

    @staticmethod
    def _segment_board_wood(image_bgr: np.ndarray) -> Tuple[Optional[np.ndarray], float]:
        scale = config.QUAD_WORKING_SIZE / max(image_bgr.shape[:2])
        small = cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        blurred = cv2.GaussianBlur(small, (config.QUAD_BLUR_KERNEL, config.QUAD_BLUR_KERNEL), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        h_chan, s_chan, v_chan = hsv[..., 0], hsv[..., 1], hsv[..., 2]

        _, s_thresh = cv2.threshold(s_chan, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        wood_raw = (
            (s_thresh > 0) & (h_chan >= 2) & (h_chan <= 40) & (v_chan > 25)
        ).astype(np.uint8) * 255

        k_open = np.ones((5, 5), np.uint8)
        wood_clean = cv2.morphologyEx(wood_raw, cv2.MORPH_OPEN, k_open)
        k_close = np.ones((config.QUAD_CLOSING_KERNEL, config.QUAD_CLOSING_KERNEL), np.uint8)
        wood_clean = cv2.morphologyEx(wood_clean, cv2.MORPH_CLOSE, k_close)

        if wood_clean.mean() < 0.03 * 255:
            wood_clean = cv2.morphologyEx(s_thresh, cv2.MORPH_CLOSE, k_close)
            wood_clean = cv2.morphologyEx(wood_clean, cv2.MORPH_OPEN, k_open)

        # Wide morphological bridging to connect wood islands separated by rows of 16 pieces
        k_bridge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))
        bridged = cv2.morphologyEx(wood_clean, cv2.MORPH_CLOSE, k_bridge)

        cnts_b, _ = cv2.findContours(bridged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts_b:
            return None, scale
        largest_b = max(cnts_b, key=cv2.contourArea)
        if cv2.contourArea(largest_b) < config.QUAD_MIN_AREA_RATIO * bridged.size:
            return None, scale

        region_mask = np.zeros_like(wood_clean)
        cv2.drawContours(region_mask, [largest_b], -1, 255, -1)
        region_mask = cv2.dilate(region_mask, np.ones((9, 9), np.uint8))
        board_wood = cv2.bitwise_and(wood_clean, region_mask)
        return board_wood, scale


class GridFitter:
    """Fits the 9 periodic square grid lines on rectified board views."""

    def fit(self, rectified_gray: np.ndarray) -> Tuple[float, float, float, float]:
        """Classical 4-DOF grid fit on a grayscale image."""
        blurred = cv2.GaussianBlur(rectified_gray, (0, 0), 2)
        size = rectified_gray.shape[0]
        margin_eval = int(0.10 * size)
        col_profile = np.median(
            np.abs(cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3))[margin_eval:-margin_eval, :],
            axis=0,
        )
        row_profile = np.median(
            np.abs(cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3))[:, margin_eval:-margin_eval],
            axis=1,
        )
        x0, sw = self._best_comb(col_profile)
        y0, sh = self._best_comb(row_profile)
        return x0, y0, sw, sh

    def fit_projective(self, rect_bgr: np.ndarray, pass_idx: int = 0) -> np.ndarray:
        """
        Projective 8-DOF fit on a BGR image:
        masks out non-wood pieces/ArUcos and optimizes tilt + linear convergence
        of the 9 lines along both axes, returning the exact 4 corners of the 8x8 area.
        """
        size = rect_bgr.shape[0]
        gx, gy, wood_valid = self._compute_wood_gradients(rect_bgr)

        max_tilt = 30.0 if pass_idx == 0 else 10.0
        max_conv = 3.0 if pass_idx == 0 else 1.2

        xt_l, xt_r, xb_l, xb_r = self._fit_projective_comb_1d(
            gx, wood_valid, axis=0, max_tilt=max_tilt, max_conv=max_conv
        )
        yl_t, yl_b, yr_t, yr_b = self._fit_projective_comb_1d(
            gy, wood_valid, axis=1, max_tilt=max_tilt, max_conv=max_conv
        )

        fsize = float(size)
        p_tl = _intersect_segments_as_lines(
            np.array([xt_l, 0.0]), np.array([xb_l, fsize]),
            np.array([0.0, yl_t]), np.array([fsize, yr_t]),
        )
        p_tr = _intersect_segments_as_lines(
            np.array([xt_r, 0.0]), np.array([xb_r, fsize]),
            np.array([0.0, yl_t]), np.array([fsize, yr_t]),
        )
        p_br = _intersect_segments_as_lines(
            np.array([xt_r, 0.0]), np.array([xb_r, fsize]),
            np.array([0.0, yl_b]), np.array([fsize, yr_b]),
        )
        p_bl = _intersect_segments_as_lines(
            np.array([xt_l, 0.0]), np.array([xb_l, fsize]),
            np.array([0.0, yl_b]), np.array([fsize, yr_b]),
        )
        return np.array([p_tl, p_tr, p_br, p_bl], dtype=np.float32)

    @staticmethod
    def _compute_wood_gradients(rect_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        hsv = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2HSV)
        h_c, s_c, v_c = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        is_wood = (s_c >= 32) & (h_c >= 2) & (h_c <= 42) & (v_c >= 45) & (v_c <= 250)
        non_wood = (~is_wood).astype(np.uint8) * 255
        non_wood_dil = cv2.dilate(
            non_wood, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        )
        wood_valid = non_wood_dil == 0

        gray = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (0, 0), 1.8)
        gx = np.abs(cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3))
        gx[~wood_valid] = 0.0
        gy[~wood_valid] = 0.0
        return gx, gy, wood_valid

    @staticmethod
    def _fit_projective_comb_1d(
        grad_map: np.ndarray,
        valid_mask: np.ndarray,
        axis: int,
        max_tilt: float = 28.0,
        max_conv: float = 2.5,
    ) -> Tuple[float, float, float, float]:
        if axis == 1:
            grad_map = grad_map.T
            valid_mask = valid_mask.T

        size = grad_map.shape[1]
        margin_perp = int(0.08 * size)
        n_strips = 16
        strip_edges = np.linspace(margin_perp, size - margin_perp, n_strips + 1, dtype=int)

        profiles = []
        t_vals = []
        weights = []

        for b in range(n_strips):
            r0, r1 = strip_edges[b], strip_edges[b + 1]
            sub_g = grad_map[r0:r1, :]
            sub_v = valid_mask[r0:r1, :]
            cnt = sub_v.sum(axis=0).astype(np.float32)
            total_valid_frac = float(sub_v.mean())
            if total_valid_frac < 0.12:
                continue
            prof = np.zeros(size, dtype=np.float32)
            min_col_cnt = max(3.0, 0.20 * (r1 - r0))
            good = cnt >= min_col_cnt
            prof[good] = sub_g[:, good].sum(axis=0) / cnt[good]
            smooth = cv2.GaussianBlur(prof.reshape(1, -1), (0, 0), 1.5).ravel()
            profiles.append(smooth)
            t_center = (0.5 * (r0 + r1) - 0.5 * size) / float(size)
            t_vals.append(t_center)
            weights.append(min(total_valid_frac, 0.70) ** 1.5)

        if not profiles:
            prof = np.median(grad_map[margin_perp:-margin_perp, :], axis=0)
            smooth = cv2.GaussianBlur(prof.reshape(1, -1), (0, 0), 1.5).ravel()
            profiles = [smooth]
            t_vals = [0.0]
            weights = [1.0]

        profiles_arr = np.array(profiles, dtype=np.float32)
        t_arr = np.array(t_vals, dtype=np.float32)
        w_arr = np.array(weights, dtype=np.float32)
        w_arr /= w_arr.sum()

        ks = np.arange(9, dtype=np.float32)
        xs_grid = np.arange(size, dtype=np.float32)

        def eval_comb(s0: float, sp: float, ds0: float, dsp: float) -> float:
            total = 0.0
            for b_i in range(len(profiles_arr)):
                tb = float(t_arr[b_i])
                pos = (s0 + ds0 * tb) + ks * (sp + dsp * tb)
                if pos[0] < 2.0 or pos[-1] > size - 3.0:
                    return -1e9
                vals = np.interp(pos, xs_grid, profiles_arr[b_i])
                total += float(w_arr[b_i]) * float(vals.sum())
            return total

        best = (-1e9, 45.0, 88.0, 0.0, 0.0)
        sp_min = config.GRID_MIN_SQUARE_RATIO * size
        sp_max = config.GRID_MAX_SQUARE_RATIO * size
        tilt_grid = (
            np.linspace(-max_tilt, max_tilt, 13, dtype=np.float32)
            if len(profiles_arr) >= 3
            else np.array([0.0], dtype=np.float32)
        )
        b_broad = np.arange(len(profiles_arr))[:, None, None, None]

        for sp in np.arange(sp_min, sp_max + 0.01, 0.75):
            s0_max = size - 8.0 * sp - 2.0
            if s0_max <= 2.0:
                continue
            s0_arr = np.arange(4.0, s0_max, 1.5, dtype=np.float32)
            shifts = t_arr[:, None] * tilt_grid[None, :]
            base = (
                s0_arr[None, None, :, None]
                + shifts[:, :, None, None]
                + float(sp) * ks[None, None, None, :]
            )
            valid_pos = (base[..., 0] >= 2.0) & (base[..., -1] <= size - 3.0)
            all_valid = valid_pos.all(axis=0)
            if not all_valid.any():
                continue
            idx0 = np.clip(np.floor(base).astype(np.int32), 0, size - 2)
            frac = base - idx0
            vals = (
                profiles_arr[b_broad, idx0] * (1.0 - frac)
                + profiles_arr[b_broad, idx0 + 1] * frac
            )
            strip_scores = vals.sum(axis=-1)
            weighted = (w_arr[:, None, None] * strip_scores).sum(axis=0)
            weighted[~all_valid] = -1e9
            t_best, s_best = np.unravel_index(int(np.argmax(weighted)), weighted.shape)
            sc = float(weighted[t_best, s_best])
            if sc > best[0]:
                best = (sc, float(s0_arr[s_best]), float(sp), float(tilt_grid[t_best]), 0.0)

        _, b_s0, b_sp, b_ds0, b_dsp = best
        for step_s0, step_sp, step_ds0, step_dsp in (
            (0.5, 0.25, 2.0, 0.5),
            (0.2, 0.10, 0.75, 0.2),
            (0.08, 0.04, 0.25, 0.08),
        ):
            improved = True
            while improved:
                improved = False
                for d_s0 in (-step_s0, 0.0, step_s0):
                    for d_sp in (-step_sp, 0.0, step_sp):
                        n_s0 = b_s0 + d_s0
                        n_sp = b_sp + d_sp
                        if not (sp_min <= n_sp <= sp_max):
                            continue
                        sc = eval_comb(n_s0, n_sp, b_ds0, b_dsp)
                        if sc > best[0]:
                            best = (sc, n_s0, n_sp, b_ds0, b_dsp)
                            b_s0, b_sp = n_s0, n_sp
                            improved = True

                if len(profiles_arr) >= 3:
                    for d_ds0 in (-step_ds0, 0.0, step_ds0):
                        for d_dsp in (-step_dsp, 0.0, step_dsp):
                            n_ds0 = b_ds0 + d_ds0
                            n_dsp = b_dsp + d_dsp
                            if abs(n_ds0) > max_tilt or abs(n_dsp) > max_conv:
                                continue
                            sc = eval_comb(b_s0, b_sp, n_ds0, n_dsp)
                            if sc > best[0]:
                                best = (sc, b_s0, b_sp, n_ds0, n_dsp)
                                b_ds0, b_dsp = n_ds0, n_dsp
                                improved = True

        s_neg = b_s0 - 0.5 * b_ds0
        e_neg = s_neg + 8.0 * (b_sp - 0.5 * b_dsp)
        s_pos = b_s0 + 0.5 * b_ds0
        e_pos = s_pos + 8.0 * (b_sp + 0.5 * b_dsp)
        return s_neg, e_neg, s_pos, e_pos

    @staticmethod
    def _best_comb(profile: np.ndarray) -> Tuple[float, float]:
        size = len(profile)
        smooth = cv2.GaussianBlur(profile.reshape(1, -1).astype(np.float32), (0, 0), 1.5).ravel()
        best = (-1.0, 0.0, float(size) / 8.0)
        for spacing in np.arange(
            config.GRID_MIN_SQUARE_RATIO * size,
            config.GRID_MAX_SQUARE_RATIO * size,
            0.5,
        ):
            for start in np.arange(0, size - 8 * spacing, 1.0):
                score = np.interp(start + spacing * np.arange(9), np.arange(size), smooth).sum()
                if score > best[0]:
                    best = (score, float(start), float(spacing))
        return best[1], best[2]


class BoardDetector:
    """Detects the chessboard in a BGR image and returns its projective BoardGeometry."""

    def __init__(self) -> None:
        self.locator = BoardQuadLocator()
        self.grid = GridFitter()

    def detect(self, image_bgr: np.ndarray, rotation: int = 0) -> Optional[BoardGeometry]:
        quad = self.locator.locate(image_bgr)
        if quad is None:
            return None

        geometry = self._fit_grid_projective(image_bgr, quad, pass_idx=0)
        for p_idx in range(1, config.GRID_REFINEMENT_PASSES + 1):
            quad = expand_quad(order_quad(geometry.outline()), config.GRID_BORDER_RATIO)
            geometry = self._fit_grid_projective(image_bgr, quad, pass_idx=p_idx)

        if rotation % 4 != 0:
            geometry = geometry.rotate(rotation)
        return geometry

    def _fit_grid_projective(
        self,
        image_bgr: np.ndarray,
        quad: np.ndarray,
        pass_idx: int = 0,
    ) -> BoardGeometry:
        size = config.BOARD_WARP_SIZE
        image_to_rect = homography_from_quad(quad, size)
        rect_bgr = cv2.warpPerspective(image_bgr, image_to_rect, (size, size))
        inner_rect_quad = self.grid.fit_projective(rect_bgr, pass_idx=pass_idx)
        board_corners = np.array([[0, 0], [8, 0], [8, 8], [0, 8]], dtype=np.float32)
        rect_to_board = cv2.getPerspectiveTransform(inner_rect_quad, board_corners)
        return BoardGeometry(board_to_image=np.linalg.inv(rect_to_board @ image_to_rect))
