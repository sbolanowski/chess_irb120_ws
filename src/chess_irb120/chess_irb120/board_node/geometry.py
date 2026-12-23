"""Geometric primitives and projective BoardGeometry model for the 8x8 chessboard."""

from dataclasses import dataclass

import cv2
import numpy as np


def order_quad(points: np.ndarray) -> np.ndarray:
    """Orders 4 vertices clockwise starting from the top-left corner."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    centre = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0])
    clockwise = pts[np.argsort(angles)]
    start = int(np.argmin(clockwise.sum(axis=1)))
    return np.roll(clockwise, -start, axis=0).astype(np.float32)


def expand_quad(quad: np.ndarray, ratio: float) -> np.ndarray:
    """Expands a quadrilateral outward from its centroid by `ratio`."""
    centre = quad.mean(axis=0)
    return (centre + (quad - centre) * (1.0 + ratio)).astype(np.float32)


def apply_homography(homography: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Projects Nx2 points through a 3x3 homography matrix."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, homography.astype(np.float64)).reshape(-1, 2)


def unit_square_quad(size: float) -> np.ndarray:
    """Corners (TL, TR, BR, BL) of an axis-aligned square with side length `size`."""
    return np.array([[0, 0], [size, 0], [size, size], [0, size]], dtype=np.float32)


def quad_area(quad: np.ndarray) -> float:
    return float(abs(cv2.contourArea(np.asarray(quad, dtype=np.float32).reshape(-1, 1, 2))))


def homography_from_quad(quad: np.ndarray, size: float, turns: int = 0) -> np.ndarray:
    """Homography mapping an image quadrilateral to a canonical `size x size` square."""
    ordered = order_quad(quad)
    if turns % 4 != 0:
        ordered = np.roll(ordered, -(turns % 4), axis=0)
    return cv2.getPerspectiveTransform(ordered, unit_square_quad(size))


@dataclass
class BoardGeometry:
    """Projective model of the 8x8 playing area (board units 0..8 <-> image pixels)."""

    board_to_image: np.ndarray
    rotation: int = 0

    @classmethod
    def from_quad(cls, quad: np.ndarray, turns: int = 0) -> 'BoardGeometry':
        """Builds a BoardGeometry from a 4x2 quadrilateral and quarter-turn rotation."""
        h_board = homography_from_quad(quad, 8.0, turns=turns)
        return cls(board_to_image=np.linalg.inv(h_board), rotation=turns % 4)

    def rotate(self, turns: int) -> 'BoardGeometry':
        """Rotates the canonical board orientation in multiples of 90 degrees from the current state."""
        t = turns % 4
        if t == 0:
            return self
        current = self.outline().astype(np.float32)
        rotated = np.roll(current, -t, axis=0)
        h_board = cv2.getPerspectiveTransform(rotated, unit_square_quad(8.0))
        return BoardGeometry(
            board_to_image=np.linalg.inv(h_board),
            rotation=(self.rotation + t) % 4,
        )

    @property
    def image_to_board(self) -> np.ndarray:
        return np.linalg.inv(self.board_to_image)

    def to_image(self, board_points: np.ndarray) -> np.ndarray:
        return apply_homography(self.board_to_image, board_points)

    def to_board(self, image_points: np.ndarray) -> np.ndarray:
        return apply_homography(self.image_to_board, image_points)

    def corner_grid(self) -> np.ndarray:
        """Image positions (9, 9, 2) of all square grid intersections [row, col]."""
        ys, xs = np.mgrid[0:9, 0:9]
        board = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float64)
        return self.to_image(board).reshape(9, 9, 2)

    def outline(self) -> np.ndarray:
        """Four outer corners of the 8x8 area in image space (TL, TR, BR, BL)."""
        return self.to_image(np.array([[0, 0], [8, 0], [8, 8], [0, 8]], dtype=float))

    def square_center(self, row: int, col: int) -> np.ndarray:
        return self.to_image(np.array([[col + 0.5, row + 0.5]], dtype=float))[0]

    def rectify(
        self,
        image: np.ndarray,
        square_px: int = 100,
        margin_squares: float = 0.0,
        flags: int = cv2.INTER_CUBIC,
    ) -> np.ndarray:
        """Generates the rectified top-down view (`8 * square_px` per side when margin_squares=0)."""
        return cv2.warpPerspective(
            image,
            self.rectification_matrix(square_px, margin_squares),
            self.rectified_size(square_px, margin_squares),
            flags=flags,
        )

    def rectification_matrix(
        self,
        square_px: int = 100,
        margin_squares: float = 0.0,
    ) -> np.ndarray:
        scale = np.array(
            [
                [square_px, 0, margin_squares * square_px],
                [0, square_px, margin_squares * square_px],
                [0, 0, 1],
            ],
            dtype=float,
        )
        return scale @ self.image_to_board

    @staticmethod
    def rectified_size(square_px: int = 100, margin_squares: float = 0.0) -> tuple:
        side = int(round((8 + 2 * margin_squares) * square_px))
        return side, side
