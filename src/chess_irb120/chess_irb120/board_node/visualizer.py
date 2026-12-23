"""
Graphical visualizer for board_node (chess_cv Jupyter Notebook style):
- Left panel : 800x800 Rectified View with translucent green mask and W/B boxes.
- Right panel: 8x8 Occupancy Heatmap in 'magma' colormap with numeric values.
"""

import os
from typing import Optional

import cv2
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from chess_irb120 import config
from chess_irb120.board_node.occupancy_detector import OccupancyResult


def draw_occupancy_overlay(
    rectified_bgr: np.ndarray,
    occupancy: OccupancyResult,
    square_px: int = config.SQUARE_SIZE_PX,
) -> np.ndarray:
    """Overlays the green piece mask and W (white) / B (black) occupancy boxes."""
    overlay = rectified_bgr.copy()

    mask_bool = occupancy.piece_mask > 0
    overlay[mask_bool] = (0.5 * overlay[mask_bool] + np.array([0, 128, 0])).astype(np.uint8)

    for r in range(8):
        for c in range(8):
            x0 = c * square_px
            y0 = r * square_px
            x1 = (c + 1) * square_px
            y1 = (r + 1) * square_px

            if occupancy.occupied[r, c]:
                is_w = bool(occupancy.is_white[r, c])
                box_color = (255, 255, 255) if is_w else (30, 30, 220)
                text_color = (0, 200, 0) if is_w else (0, 0, 255)
                label = 'W' if is_w else 'B'

                cv2.rectangle(overlay, (x0 + 4, y0 + 4), (x1 - 4, y1 - 4), box_color, 2)
                cv2.putText(
                    overlay,
                    label,
                    (x0 + 10, y0 + 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    text_color,
                    2,
                    cv2.LINE_AA,
                )
    return overlay


def render_board_dashboard(
    rectified_bgr: np.ndarray,
    occupancy: OccupancyResult,
    frame_id: str = '',
    square_px: int = config.SQUARE_SIZE_PX,
) -> np.ndarray:
    """
    Renders an in-memory Matplotlib figure matching the Jupyter Notebook layout:
    [Rectified View with W/B detections] + [8x8 Magma Occupancy Heatmap].
    """
    overlay_bgr = draw_occupancy_overlay(rectified_bgr, occupancy, square_px=square_px)
    overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)

    fig = Figure(figsize=(12.8, 6.2), dpi=110, facecolor='white')
    canvas = FigureCanvasAgg(fig)
    ax_rect, ax_heat = fig.subplots(1, 2)

    # 1. Rectified view with W / B occupancy overlay
    ax_rect.imshow(overlay_rgb)
    ax_rect.set_title(
        f'Rectified: {occupancy.count} pieces '
        f'(W: {occupancy.white_count} | B: {occupancy.black_count})',
        fontsize=12,
        fontweight='bold',
        pad=10,
    )
    ax_rect.axis('off')

    # 2. 8x8 Occupancy Heatmap (Magma 0.00 .. 1.00)
    im_heat = ax_heat.imshow(occupancy.score, cmap='magma', vmin=0.0, vmax=1.0)
    ax_heat.set_title(
        f'8x8 Occupancy Heatmap (Detected: {occupancy.count})',
        fontsize=12,
        fontweight='bold',
        pad=10,
    )
    ax_heat.set_xticks(range(8))
    ax_heat.set_xticklabels(['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'])
    ax_heat.set_yticks(range(8))
    ax_heat.set_yticklabels(['8', '7', '6', '5', '4', '3', '2', '1'])
    fig.colorbar(im_heat, ax=ax_heat, fraction=0.046, pad=0.04)

    for r in range(8):
        for c in range(8):
            val = float(occupancy.score[r, c])
            txt_color = 'black' if val > 0.5 else 'white'
            ax_heat.text(
                c,
                r,
                f'{val:.2f}',
                ha='center',
                va='center',
                color=txt_color,
                fontsize=9,
            )

    if frame_id:
        fig.suptitle(f'Board Node — {frame_id}', fontsize=11, color='#444444', y=0.98)
        fig.tight_layout(rect=[0.0, 0.03, 1.0, 0.94])
    else:
        fig.tight_layout(rect=[0.0, 0.03, 1.0, 0.98])
    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba())
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)


def render_waiting_dashboard() -> np.ndarray:
    """Generates the initial dashboard view before the first frame arrives from webcam_node."""
    fig = Figure(figsize=(12.8, 6.2), dpi=110, facecolor='white')
    canvas = FigureCanvasAgg(fig)
    ax = fig.subplots(1, 1)
    ax.set_facecolor('#f5f6f8')
    ax.text(
        0.5,
        0.56,
        'Board Node started — waiting for image',
        ha='center',
        va='center',
        fontsize=15,
        fontweight='bold',
        color='#222222',
    )
    ax.text(
        0.5,
        0.43,
        'Press [SPACE] in the webcam_node terminal to capture the first frame\n'
        'and display the 800x800 Rectified View + 8x8 Occupancy Heatmap.',
        ha='center',
        va='center',
        fontsize=11,
        color='#555555',
    )
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba())
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)


class BoardWindow:
    """Manages the interactive GUI window that replaces the dedicated console for board_node."""

    def __init__(
        self,
        enabled: bool = True,
        window_title: str = config.BOARD_WINDOW_TITLE,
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
        self.show(render_waiting_dashboard())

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
