"""
Per-square occupancy and piece-color detection on the 800x800 rectified chessboard
(ported from chess_cv/chess_vision/occupancy/).
"""

from dataclasses import dataclass

import cv2
import numpy as np

from chess_irb120 import config


def parity_map(square_px: int) -> np.ndarray:
    """Square-color parity map (0/1) for an 8x8 rectified chessboard."""
    return (np.add.outer(np.arange(8), np.arange(8)) % 2).repeat(square_px, 0).repeat(square_px, 1)


@dataclass
class SquareColorModel:
    """HSV saturation and brightness reference for empty light and dark squares."""

    saturation: np.ndarray
    value: np.ndarray

    @classmethod
    def fit(cls, hsv: np.ndarray, square_px: int) -> 'SquareColorModel':
        parity = parity_map(square_px)
        sat = [
            max(1.0, float(np.percentile(hsv[..., 1][parity == k], config.OCC_SATURATION_PERCENTILE)))
            for k in (0, 1)
        ]
        val = [
            max(1.0, float(np.median(hsv[..., 2][parity == k])))
            for k in (0, 1)
        ]
        return cls(np.array(sat, dtype=np.float32), np.array(val, dtype=np.float32))

    def references(self, square_px: int):
        parity = parity_map(square_px)
        return self.saturation[parity], self.value[parity]


@dataclass
class OccupancyResult:
    """8x8 matrix result of occupancy and color analysis on the rectified view."""

    occupied: np.ndarray     # (8, 8) bool
    score: np.ndarray        # (8, 8) fraction of piece pixels in central region [0..1]
    is_white: np.ndarray     # (8, 8) bool (meaningful on occupied squares)
    piece_mask: np.ndarray   # (800, 800) uint8 (255 = pixel belonging to a piece)

    @property
    def count(self) -> int:
        return int(self.occupied.sum())

    @property
    def white_count(self) -> int:
        return int(np.sum(self.occupied & self.is_white))

    @property
    def black_count(self) -> int:
        return int(np.sum(self.occupied & (~self.is_white)))


class OccupancyDetector:
    """Glare-free piece segmentation using relative S/S_ref and V/V_ref ratios."""

    def __init__(self, square_px: int = config.SQUARE_SIZE_PX) -> None:
        self.square_px = square_px

    def segment(self, rectified_bgr: np.ndarray):
        sq = self.square_px
        blurred = cv2.GaussianBlur(
            rectified_bgr,
            (config.OCC_BLUR_KERNEL, config.OCC_BLUR_KERNEL),
            0,
        )
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV).astype(np.float32)
        model = SquareColorModel.fit(hsv, sq)
        sat_ref, val_ref = model.references(sq)
        value_ratio = hsv[..., 2] / val_ref
        s_ratio = hsv[..., 1] / sat_ref

        parity = parity_map(sq)
        dark_idx = int(np.argmin(model.value))
        light_idx = int(np.argmax(model.value))

        is_black_pixel = value_ratio < config.OCC_VALUE_RATIO
        is_white_dark_sq = (
            (parity == dark_idx)
            & (s_ratio < config.OCC_SATURATION_RATIO)
            & (value_ratio >= 0.92)
        )
        is_white_light_sq = (
            (parity == light_idx)
            & (s_ratio < config.OCC_SATURATION_RATIO)
            & (value_ratio >= 0.80)
        )

        piece = is_black_pixel | is_white_dark_sq | is_white_light_sq
        mask = piece.astype(np.uint8) * 255
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            np.ones((config.OCC_OPEN_KERNEL, config.OCC_OPEN_KERNEL), np.uint8),
        )
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            np.ones((config.OCC_CLOSE_KERNEL, config.OCC_CLOSE_KERNEL), np.uint8),
        )
        return mask, value_ratio

    def detect(self, rectified_bgr: np.ndarray) -> OccupancyResult:
        sq = self.square_px
        mask, value_ratio = self.segment(rectified_bgr)
        score = np.zeros((8, 8), dtype=np.float32)
        brightness = np.zeros((8, 8), dtype=np.float32)
        margin = int(sq * (1.0 - config.OCC_CENTRE_RATIO) / 2.0)

        for r in range(8):
            for c in range(8):
                window = (
                    slice(r * sq + margin, (r + 1) * sq - margin),
                    slice(c * sq + margin, (c + 1) * sq - margin),
                )
                piece = mask[window] > 0
                score[r, c] = float(piece.mean())
                if piece.any():
                    brightness[r, c] = float(np.median(value_ratio[window][piece]))

        occupied = score > config.OCC_OCCUPIED_FRACTION
        return OccupancyResult(
            occupied=occupied,
            score=score,
            is_white=brightness > config.OCC_WHITE_VALUE_RATIO,
            piece_mask=mask,
        )
