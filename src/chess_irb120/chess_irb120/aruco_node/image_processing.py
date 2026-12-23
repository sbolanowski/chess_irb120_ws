"""
Image preprocessing utilities for ArUco marker detection
(ported from aruco_vision_cv/utils/image_processing.py).
"""

from pathlib import Path
from typing import Tuple, Union

import cv2
import numpy as np


def load_image(image_path: Union[str, Path], as_gray: bool = False) -> np.ndarray:
    """Loads an image, validating that the file exists and can be decoded by OpenCV."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f'Image not found at path: {path.resolve()}')

    flags = cv2.IMREAD_GRAYSCALE if as_gray else cv2.IMREAD_COLOR
    img = cv2.imread(str(path), flags)
    if img is None:
        raise ValueError(f'Failed to decode image at: {path.resolve()}')

    return img


def enhance_contrast_clahe(
    img: np.ndarray,
    clip_limit: float = 2.5,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Applies CLAHE adaptive histogram equalization without clipping highlights."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    if len(img.shape) == 2:
        return clahe.apply(img)

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab_planes = list(cv2.split(lab))
    lab_planes[0] = clahe.apply(lab_planes[0])
    lab_merged = cv2.merge(lab_planes)
    return cv2.cvtColor(lab_merged, cv2.COLOR_LAB2BGR)


def preprocess_image(
    img_bgr: np.ndarray,
    use_clahe: bool = True,
    blur_ksize: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Converts to grayscale with optional CLAHE equalization and Gaussian smoothing."""
    enhanced_bgr = enhance_contrast_clahe(img_bgr) if use_clahe else img_bgr.copy()
    gray = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2GRAY)

    if blur_ksize > 1:
        if blur_ksize % 2 == 0:
            blur_ksize += 1
        gray = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)

    return gray, enhanced_bgr
