"""
Visualization and verification utilities for ArUco markers and associated chess pieces
(ported from aruco_vision_cv/utils/visualization.py and adapted for the 32 chess pieces).
"""

import os
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import matplotlib.patheffects as patheffects
import numpy as np

from chess_irb120 import config
from chess_irb120.aruco_node.aruco_detector import DetectedMarker, generate_synthetic_aruco_marker
from chess_irb120.board_node.occupancy_detector import OccupancyResult
from chess_irb120.board_node.visualizer import draw_occupancy_overlay
from chess_irb120.common.board_utils import FILES

matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans']

_SOLID_PIECE_GLYPHS = {
    'K': '\u265a',
    'Q': '\u265b',
    'R': '\u265c',
    'B': '\u265d',
    'N': '\u265e',
    'P': '\u265f',
}


def render_marker_4x4_grid_overlay(
    warped_bgr: np.ndarray,
    bit_matrix_4x4: np.ndarray,
) -> np.ndarray:
    """Overlays the 4x4 bit grid onto the rectified 6x6 patch showing 0/1 bit values."""
    canvas = warped_bgr.copy()
    if len(canvas.shape) == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)

    size = canvas.shape[0]
    cell_px = size // 6
    inner_start = cell_px
    inner_end = 5 * cell_px

    cv2.rectangle(canvas, (2, 2), (size - 3, size - 3), color=(80, 80, 80), thickness=1)

    grid_color = (0, 215, 255)
    for i in range(1, 4):
        pos = inner_start + i * cell_px
        cv2.line(canvas, (pos, inner_start), (pos, inner_end), grid_color, 1, cv2.LINE_AA)
        cv2.line(canvas, (inner_start, pos), (inner_end, pos), grid_color, 1, cv2.LINE_AA)

    cv2.rectangle(canvas, (inner_start, inner_start), (inner_end, inner_end), color=(0, 255, 0), thickness=2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    for r in range(4):
        for c in range(4):
            bit_val = int(bit_matrix_4x4[r, c])
            cx = inner_start + c * cell_px + cell_px // 2
            cy = inner_start + r * cell_px + cell_px // 2
            if bit_val == 1:
                cv2.circle(canvas, (cx, cy), 8, (20, 20, 20), -1, cv2.LINE_AA)
                cv2.circle(canvas, (cx, cy), 8, (255, 220, 0), 1, cv2.LINE_AA)
                cv2.putText(canvas, '1', (cx - 4, cy + 4), font, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
            else:
                cv2.circle(canvas, (cx, cy), 8, (20, 20, 20), -1, cv2.LINE_AA)
                cv2.circle(canvas, (cx, cy), 8, (60, 80, 255), 1, cv2.LINE_AA)
                cv2.putText(canvas, '0', (cx - 4, cy + 4), font, 0.35, (140, 160, 255), 1, cv2.LINE_AA)

    return canvas


def create_marker_analysis_triplet(
    marker: DetectedMarker,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns the RGB triplet (Warp + Border | 4x4 0/1 Grid | Synthetic Marker)."""
    warped_bgr = marker.warped_patch
    bits_to_show = (
        marker.matched_bit_matrix_4x4
        if marker.matched_bit_matrix_4x4 is not None
        else marker.bit_matrix_4x4
    )
    grid_bgr = render_marker_4x4_grid_overlay(warped_bgr, bits_to_show)
    if marker.synthetic_marker is not None:
        synth_bgr = marker.synthetic_marker.copy()
    else:
        synth_bgr, _ = generate_synthetic_aruco_marker(
            marker.id, marker.dictionary_name, canonical_size=warped_bgr.shape[0]
        )

    return (
        cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2RGB),
        cv2.cvtColor(grid_bgr, cv2.COLOR_BGR2RGB),
        cv2.cvtColor(synth_bgr, cv2.COLOR_BGR2RGB),
    )


def draw_markers_clean_id(
    img_bgr: np.ndarray,
    markers: List[DetectedMarker],
    draw_orientation: bool = True,
    show_piece_code: bool = False,
    polygon_thickness: int = 2,
    font_scale: Optional[float] = None,
    font_thickness: Optional[int] = None,
    box_color: Tuple[int, int, int] = (0, 255, 0),
) -> np.ndarray:
    """Draws the outline, orientation, and ID badge (optionally with associated piece code `wP`/`bK`)."""
    annotated = img_bgr.copy()

    for m in markers:
        pts = m.corners.astype(np.int32).reshape((-1, 1, 2))
        avg_side = m.perimeter / 4.0

        f_scale = font_scale if font_scale is not None else max(0.32, min(0.60, avg_side / 120.0))
        f_thick = font_thickness if font_thickness is not None else (1 if f_scale < 0.48 else 2)
        p_thick = max(1, int(round(avg_side / 35.0))) if polygon_thickness is None else polygon_thickness

        poly_color = box_color
        if show_piece_code and m.piece_color:
            poly_color = (255, 220, 60) if m.piece_color == 'white' else (80, 120, 255)

        cv2.polylines(annotated, [pts], isClosed=True, color=poly_color, thickness=p_thick, lineType=cv2.LINE_AA)

        tl = tuple(m.corners[0].astype(int))
        cv2.circle(annotated, tl, radius=max(2, int(avg_side / 16.0)), color=(0, 0, 255), thickness=-1, lineType=cv2.LINE_AA)

        cx, cy = int(round(m.center[0])), int(round(m.center[1]))

        if draw_orientation and avg_side >= 35.0:
            top_mid = (m.corners[0] + m.corners[1]) / 2.0
            tx, ty = int(round(top_mid[0])), int(round(top_mid[1]))
            dx, dy = tx - cx, ty - cy
            arrow_tip = (cx + int(1.25 * dx), cy + int(1.25 * dy))
            cv2.arrowedLine(
                annotated,
                (cx, cy),
                arrow_tip,
                color=(0, 255, 255),
                thickness=max(1, p_thick),
                tipLength=0.25,
                line_type=cv2.LINE_AA,
            )

        if show_piece_code and m.piece_short_code:
            label = f'{m.id}:{m.piece_short_code}'
        else:
            label = str(m.id)

        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(label, font, f_scale, f_thick)

        if show_piece_code and m.piece_short_code:
            pad_x, pad_y = 4, 4
            x0, y0 = cx - tw // 2 - pad_x, cy - th // 2 - pad_y
            x1, y1 = cx + tw // 2 + pad_x, cy + th // 2 + pad_y
            cv2.rectangle(annotated, (x0, y0), (x1, y1), (18, 18, 18), -1)
            cv2.rectangle(annotated, (x0, y0), (x1, y1), poly_color, 1, cv2.LINE_AA)
        else:
            radius = max(int(avg_side * 0.24), int(max(tw, th) / 2) + 3)
            cv2.circle(annotated, (cx, cy), radius, (15, 15, 15), -1, lineType=cv2.LINE_AA)
            cv2.circle(annotated, (cx, cy), radius, (0, 255, 255), max(1, p_thick - 1), lineType=cv2.LINE_AA)

        text_pos = (cx - tw // 2, cy + th // 2)
        cv2.putText(annotated, label, text_pos, font, f_scale, (255, 255, 255), f_thick, lineType=cv2.LINE_AA)

    return annotated


def crop_and_zoom_markers(
    img_bgr: np.ndarray,
    markers: List[DetectedMarker],
    padding: int = 35,
    upscale_factor: float = 4.0,
) -> Tuple[np.ndarray, List[DetectedMarker], Tuple[int, int, int, int]]:
    """Crops the marker ROI, upscales it with Lanczos4, and remaps all coordinates."""
    if not markers:
        return img_bgr.copy(), [], (0, 0, img_bgr.shape[1], img_bgr.shape[0])

    h_img, w_img = img_bgr.shape[:2]
    all_pts = np.vstack([m.corners for m in markers])

    x_min = max(0, int(np.min(all_pts[:, 0])) - padding)
    y_min = max(0, int(np.min(all_pts[:, 1])) - padding)
    x_max = min(w_img, int(np.max(all_pts[:, 0])) + padding)
    y_max = min(h_img, int(np.max(all_pts[:, 1])) + padding)

    crop = img_bgr[y_min:y_max, x_min:x_max].copy()
    zoomed = cv2.resize(
        crop, None, fx=upscale_factor, fy=upscale_factor, interpolation=cv2.INTER_LANCZOS4
    )

    offset = np.array([x_min, y_min], dtype=np.float32)
    remapped_markers: List[DetectedMarker] = []

    for m in markers:
        new_corners = (m.corners - offset) * upscale_factor
        new_center = (
            float((m.center[0] - x_min) * upscale_factor),
            float((m.center[1] - y_min) * upscale_factor),
        )
        remapped_markers.append(
            DetectedMarker(
                id=m.id,
                dictionary_name=m.dictionary_name,
                corners=new_corners.astype(np.float32),
                center=new_center,
                orientation_deg=m.orientation_deg,
                perimeter=float(m.perimeter * upscale_factor),
                warped_patch=m.warped_patch,
                bit_matrix_4x4=m.bit_matrix_4x4,
                cell_scores_4x4=m.cell_scores_4x4,
                matched_bit_matrix_4x4=m.matched_bit_matrix_4x4,
                synthetic_marker=m.synthetic_marker,
                hamming_distance=m.hamming_distance,
                confidence=m.confidence,
                piece_color=m.piece_color,
                piece_type=m.piece_type,
                fen_symbol=m.fen_symbol,
                piece_short_code=m.piece_short_code,
                start_square=m.start_square,
                piece_label=m.piece_label,
                piece_glyph=m.piece_glyph,
                board_square=m.board_square,
            )
        )

    return zoomed, remapped_markers, (x_min, y_min, x_max, y_max)


def render_full_image_with_legible_ids(
    img_bgr: np.ndarray,
    markers: List[DetectedMarker],
    upscale_canvas: float = 2.5,
) -> np.ndarray:
    """Upscales the original frame so ID labels remain sharp in the full-scene view."""
    full_hi, scaled_markers, _ = crop_and_zoom_markers(
        img_bgr,
        markers,
        padding=max(img_bgr.shape[0], img_bgr.shape[1]),
        upscale_factor=upscale_canvas,
    )
    return draw_markers_clean_id(
        full_hi,
        scaled_markers,
        draw_orientation=False,
        show_piece_code=False,
        polygon_thickness=2,
        font_scale=0.45,
        font_thickness=1,
    )


def render_aruco_verification_panel(
    img_full_bgr: np.ndarray,
    markers: List[DetectedMarker],
) -> np.ndarray:
    """
    Generates a diagnostic summary BGR image with:
    - Left: Original full scene with the ROI and all 32 detected IDs.
    - Right: High-resolution 4x zoom showing each `ID:Piece` (`0:wP` .. `31:bK`).
    """
    zoomed_img, zoomed_markers, roi_bbox = crop_and_zoom_markers(
        img_full_bgr, markers, padding=30, upscale_factor=4.5
    )
    annotated_zoom = draw_markers_clean_id(
        zoomed_img,
        zoomed_markers,
        draw_orientation=False,
        show_piece_code=True,
        polygon_thickness=2,
        font_scale=0.42,
        font_thickness=1,
    )

    if markers:
        full_annot = render_full_image_with_legible_ids(img_full_bgr, markers, upscale_canvas=2.5)
        x1, y1, x2, y2 = [int(round(v * 2.5)) for v in roi_bbox]
        cv2.rectangle(full_annot, (x1, y1), (x2, y2), (0, 255, 0), 4)
    else:
        full_annot = img_full_bgr.copy()

    fig = Figure(figsize=(16, 7.5), dpi=120, facecolor='white')
    canvas = FigureCanvasAgg(fig)
    ax_left, ax_right = fig.subplots(1, 2)

    ax_left.imshow(cv2.cvtColor(full_annot, cv2.COLOR_BGR2RGB))
    ax_left.set_title(
        f'Full Scene — {len(markers)} ArUcos Detected',
        fontsize=12,
        fontweight='bold',
    )
    ax_left.axis('off')

    ax_right.imshow(cv2.cvtColor(annotated_zoom, cv2.COLOR_BGR2RGB))
    ax_right.set_title(
        'Zoomed ROI — ID:Piece Mapping (w=White, b=Black)',
        fontsize=12,
        fontweight='bold',
    )
    ax_right.axis('off')

    fig.tight_layout()
    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba())
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)


def render_aruco_board_dashboard(
    board_state: Dict[str, Any],
    frame_id: str = '',
    rectified_bgr: Optional[np.ndarray] = None,
    occupancy: Optional[Any] = None,
    square_px: int = config.SQUARE_SIZE_PX,
) -> np.ndarray:
    """
    Renders the unified 2x2 computer vision dashboard window:
    - Row 1, Col 1: 800x800 rectified view with green occupancy mask and W/B boxes.
    - Row 1, Col 2: 8x8 occupancy heatmap in 'magma' colormap with numeric values [0..1].
    - Row 2, Col 1: 8x8 heatmap-style table showing only the ArUco ID per square.
    - Row 2, Col 2: Digital 8x8 chessboard with pieces matching the detected state.
    """
    aruco_id_grid = board_state.get('aruco_id_grid') or [[None] * 8 for _ in range(8)]
    piece_grid = board_state.get('grid') or [['.'] * 8 for _ in range(8)]
    fen_full = str(board_state.get('fen', ''))
    detected_count = int(board_state.get('detected_count', 0))

    white_count = sum(
        1 for row in piece_grid for ch in row if isinstance(ch, str) and ch.isalpha() and ch.isupper()
    )
    black_count = sum(
        1 for row in piece_grid for ch in row if isinstance(ch, str) and ch.isalpha() and ch.islower()
    )

    fig = Figure(figsize=(13.0, 11.0), dpi=95, facecolor='white')
    canvas = FigureCanvasAgg(fig)
    axs = fig.subplots(2, 2)
    ax_rect, ax_occ = axs[0, 0], axs[0, 1]
    ax_ids, ax_board = axs[1, 0], axs[1, 1]

    # ==========================================================================
    # 1. Top-Left Panel: Rectified View with W / B Detections
    # ==========================================================================
    if rectified_bgr is not None:
        if occupancy is not None and isinstance(occupancy, OccupancyResult):
            overlay_bgr = draw_occupancy_overlay(rectified_bgr, occupancy, square_px=square_px)
            occ_cnt = occupancy.count
            w_occ = occupancy.white_count
            b_occ = occupancy.black_count
        elif occupancy is not None and isinstance(occupancy, dict):
            overlay_bgr = rectified_bgr.copy()
            occ_cnt = int(occupancy.get('pieces_count') or occupancy.get('total_occupied') or 0)
            w_occ = int(occupancy.get('white_count', 0))
            b_occ = int(occupancy.get('black_count', 0))
            occ_mat = occupancy.get('occupied')
            is_w_mat = occupancy.get('is_white')
            if occ_mat is not None and is_w_mat is not None:
                for r in range(8):
                    for c in range(8):
                        if occ_mat[r][c]:
                            is_w = bool(is_w_mat[r][c])
                            b_color = (255, 255, 255) if is_w else (30, 30, 220)
                            t_color = (0, 200, 0) if is_w else (0, 0, 255)
                            lbl = 'W' if is_w else 'B'
                            x0, y0 = c * square_px, r * square_px
                            x1, y1 = (c + 1) * square_px, (r + 1) * square_px
                            cv2.rectangle(overlay_bgr, (x0 + 4, y0 + 4), (x1 - 4, y1 - 4), b_color, 2)
                            cv2.putText(
                                overlay_bgr,
                                lbl,
                                (x0 + 10, y0 + 28),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7,
                                t_color,
                                2,
                                cv2.LINE_AA,
                            )
        else:
            overlay_bgr = rectified_bgr.copy()
            occ_cnt = detected_count
            w_occ = white_count
            b_occ = black_count

        ax_rect.imshow(cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB))
        ax_rect.set_title(
            f'1. Rectified View ({occ_cnt} pieces | W: {w_occ} | B: {b_occ})',
            fontsize=11,
            fontweight='bold',
            pad=8,
        )
    else:
        placeholder = np.full((800, 800, 3), 245, dtype=np.uint8)
        for r in range(8):
            for c in range(8):
                col_val = 240 if (r + c) % 2 == 0 else 225
                placeholder[r * 100 : (r + 1) * 100, c * 100 : (c + 1) * 100] = (
                    col_val,
                    col_val,
                    col_val,
                )
        cv2.putText(
            placeholder,
            'Waiting for rectified view',
            (180, 410),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (90, 90, 90),
            2,
            cv2.LINE_AA,
        )
        ax_rect.imshow(cv2.cvtColor(placeholder, cv2.COLOR_BGR2RGB))
        ax_rect.set_title('1. Rectified View (Waiting)', fontsize=11, fontweight='bold', pad=8)
    ax_rect.axis('off')

    # ==========================================================================
    # 2. Top-Right Panel: 8x8 Occupancy Heatmap (Magma)
    # ==========================================================================
    if occupancy is not None and isinstance(occupancy, OccupancyResult):
        score_matrix = np.asarray(occupancy.score, dtype=np.float32)
        occ_disp_count = occupancy.count
    elif occupancy is not None and isinstance(occupancy, dict) and ('occupancy_scores' in occupancy or 'score' in occupancy):
        score_matrix = np.asarray(occupancy.get('occupancy_scores') or occupancy.get('score'), dtype=np.float32)
        occ_disp_count = int(occupancy.get('pieces_count') or occupancy.get('total_occupied') or 0)
    else:
        score_matrix = np.zeros((8, 8), dtype=np.float32)
        for r in range(8):
            for c in range(8):
                if piece_grid[r][c] != '.':
                    score_matrix[r, c] = 0.98
        occ_disp_count = detected_count

    im_occ = ax_occ.imshow(score_matrix, cmap='magma', vmin=0.0, vmax=1.0)
    ax_occ.set_title(
        f'2. 8x8 Occupancy Heatmap (Detected: {occ_disp_count})',
        fontsize=11,
        fontweight='bold',
        pad=8,
    )
    ax_occ.set_xticks(range(8))
    ax_occ.set_xticklabels(list(FILES), fontsize=9, fontweight='bold')
    ax_occ.set_yticks(range(8))
    ax_occ.set_yticklabels([str(8 - r) for r in range(8)], fontsize=9, fontweight='bold')
    for r in range(8):
        for c in range(8):
            val = float(score_matrix[r, c])
            txt_color = 'black' if val > 0.52 else 'white'
            ax_occ.text(c, r, f'{val:.2f}', ha='center', va='center', color=txt_color, fontsize=8.5)
    cbar_occ = fig.colorbar(im_occ, ax=ax_occ, fraction=0.046, pad=0.04, ticks=[0.0, 0.25, 0.5, 0.75, 1.0])
    cbar_occ.ax.tick_params(labelsize=8)
    cbar_occ.set_label('Occupancy Level [0..1]', fontsize=8)

    # ==========================================================================
    # 3. Bottom-Left Panel: 8x8 ArUco ID Matrix (Viridis)
    # ==========================================================================
    id_float = np.full((8, 8), np.nan, dtype=np.float32)
    for r in range(8):
        for c in range(8):
            val = aruco_id_grid[r][c]
            if val is not None:
                id_float[r, c] = float(val)

    masked_ids = np.ma.masked_invalid(id_float)
    cmap_v = matplotlib.colormaps['viridis'].copy()
    cmap_v.set_bad(color='#181b22')

    im_ids = ax_ids.imshow(masked_ids, cmap=cmap_v, vmin=0.0, vmax=31.0)
    ax_ids.set_title(
        f'3. 8x8 ArUco ID Matrix (Detected: {detected_count})',
        fontsize=11,
        fontweight='bold',
        pad=8,
    )
    ax_ids.set_xticks(range(8))
    ax_ids.set_xticklabels(list(FILES), fontsize=9, fontweight='bold')
    ax_ids.set_yticks(range(8))
    ax_ids.set_yticklabels([str(8 - r) for r in range(8)], fontsize=9, fontweight='bold')
    ax_ids.set_xticks(np.arange(-0.5, 8, 1), minor=True)
    ax_ids.set_yticks(np.arange(-0.5, 8, 1), minor=True)
    ax_ids.grid(which='minor', color='#2e3440', linestyle='-', linewidth=0.8)
    ax_ids.tick_params(which='minor', bottom=False, left=False)

    cbar_ids = fig.colorbar(im_ids, ax=ax_ids, fraction=0.046, pad=0.04, ticks=[0, 8, 15, 24, 31])
    cbar_ids.ax.tick_params(labelsize=8)
    cbar_ids.set_label('ArUco ID (0..15 White | 16..31 Black)', fontsize=8)

    for r in range(8):
        for c in range(8):
            val = aruco_id_grid[r][c]
            if val is not None:
                rgba_cell = cmap_v(float(val) / 31.0)
                lum = 0.299 * rgba_cell[0] + 0.587 * rgba_cell[1] + 0.114 * rgba_cell[2]
                txt_color = '#111111' if lum > 0.52 else '#ffffff'
                ax_ids.text(
                    c,
                    r,
                    f'{int(val)}',
                    ha='center',
                    va='center',
                    color=txt_color,
                    fontsize=10,
                    fontweight='bold',
                )
            else:
                ax_ids.text(
                    c,
                    r,
                    '-',
                    ha='center',
                    va='center',
                    color='#4b5263',
                    fontsize=8.5,
                )

    # ==========================================================================
    # 4. Bottom-Right Panel: Digital Chessboard
    # ==========================================================================
    board_rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    light_sq = np.array([240, 217, 181], dtype=np.uint8)  # #F0D9B5
    dark_sq = np.array([181, 136, 99], dtype=np.uint8)    # #B58863
    for r in range(8):
        for c in range(8):
            board_rgb[r, c] = light_sq if (r + c) % 2 == 0 else dark_sq

    ax_board.imshow(board_rgb, interpolation='nearest')
    ax_board.set_title(
        f'4. Digital Board: {white_count + black_count} pieces (W: {white_count} | B: {black_count})',
        fontsize=11,
        fontweight='bold',
        pad=8,
    )
    ax_board.set_xticks(range(8))
    ax_board.set_xticklabels(list(FILES), fontsize=9, fontweight='bold')
    ax_board.set_yticks(range(8))
    ax_board.set_yticklabels([str(8 - r) for r in range(8)], fontsize=9, fontweight='bold')
    ax_board.set_xticks(np.arange(-0.5, 8, 1), minor=True)
    ax_board.set_yticks(np.arange(-0.5, 8, 1), minor=True)
    ax_board.grid(which='minor', color='#6b4c30', linestyle='-', linewidth=0.7)
    ax_board.tick_params(which='minor', bottom=False, left=False)
    for spine in ax_board.spines.values():
        spine.set_edgecolor('#4a3520')
        spine.set_linewidth(1.5)

    for r in range(8):
        for c in range(8):
            ch = piece_grid[r][c]
            if not isinstance(ch, str) or ch == '.' or not ch.isalpha():
                continue
            glyph = _SOLID_PIECE_GLYPHS.get(ch.upper(), ch.upper())
            is_white_piece = ch.isupper()
            fill_color = '#ffffff' if is_white_piece else '#1c1c1c'
            stroke_color = '#181818' if is_white_piece else '#f5f5f5'
            stroke_width = 2.4 if is_white_piece else 1.8

            ax_board.text(
                c,
                r + 0.04,
                glyph,
                ha='center',
                va='center',
                fontsize=23,
                color=fill_color,
                path_effects=[
                    patheffects.withStroke(linewidth=stroke_width, foreground=stroke_color)
                ],
            )

    title_str = f'ABB IRB 120 Chess Vision — {frame_id}' if frame_id else 'ABB IRB 120 Chess Vision — Unified 2x2 Dashboard'
    fig.suptitle(title_str, fontsize=12.5, fontweight='bold', color='#222222', y=0.985)
    if fen_full:
        fig.text(
            0.5,
            0.012,
            f'FEN: {fen_full}',
            ha='center',
            va='center',
            fontsize=9.5,
            family='monospace',
            color='#222222',
            bbox={'boxstyle': 'round,pad=0.3', 'facecolor': '#f3f4f6', 'edgecolor': '#d1d5db'},
        )
        fig.tight_layout(rect=[0.0, 0.035, 1.0, 0.965])
    else:
        fig.tight_layout(rect=[0.0, 0.02, 1.0, 0.965])

    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba())
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)


def render_waiting_aruco_dashboard() -> np.ndarray:
    """Generates the initial view of the unified 2x2 window before the first capture arrives."""
    fig = Figure(figsize=(13.0, 11.0), dpi=95, facecolor='white')
    canvas = FigureCanvasAgg(fig)
    ax = fig.subplots(1, 1)
    ax.set_facecolor('#f5f6f8')
    ax.text(
        0.5,
        0.56,
        'Unified Computer Vision Window — Waiting for image',
        ha='center',
        va='center',
        fontsize=15,
        fontweight='bold',
        color='#222222',
    )
    ax.text(
        0.5,
        0.44,
        'Integrated 2x2 panels:\n'
        '• [Row 1] 800x800 Rectified View  +  8x8 Occupancy Heatmap\n'
        '• [Row 2] 8x8 ArUco ID Matrix     +  Digital Chessboard\n\n'
        'Press [SPACE] in the webcam_node terminal to capture the initial frame.',
        ha='center',
        va='center',
        fontsize=11.5,
        color='#444444',
        linespacing=1.6,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba())
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)


class ArucoWindow:
    """Manages the interactive GUI window of `aruco_node` (8x8 ID Matrix + Digital Board)."""

    def __init__(
        self,
        enabled: bool = True,
        window_title: str = config.ARUCO_WINDOW_TITLE,
    ) -> None:
        self._title = window_title
        has_display = bool(os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'))
        in_pytest = bool(os.environ.get('PYTEST_CURRENT_TEST'))
        self.enabled = bool(enabled and has_display and not in_pytest)
        self._window_created = False
        self._current_image: Optional[np.ndarray] = None

    def open_initial(self) -> None:
        if not self.enabled:
            return
        self.show(render_waiting_aruco_dashboard())

    def show(self, dashboard_bgr: np.ndarray) -> None:
        self._current_image = dashboard_bgr
        if not self.enabled:
            return
        if not self._window_created:
            cv2.namedWindow(self._title, cv2.WINDOW_NORMAL)
            h, w = dashboard_bgr.shape[:2]
            cv2.resizeWindow(self._title, w, h)
            self._window_created = True
        cv2.imshow(self._title, dashboard_bgr)
        cv2.waitKey(1)

    def spin_gui_events(self) -> None:
        if self.enabled and self._window_created:
            cv2.waitKey(1)

    def close(self) -> None:
        if self.enabled and self._window_created:
            try:
                cv2.destroyWindow(self._title)
                cv2.waitKey(1)
            except cv2.error:
                pass
            self._window_created = False
