"""Node 3A subpackage (`aruco_node`): 4x4 optical ArUco detection, piece mapping, and ROS 2 node."""

from chess_irb120.aruco_node.aruco_detector import (
    ArUcoDetectorPipeline,
    DetectedMarker,
    analyze_and_classify_marker_4x4,
    detect_and_analyze_all_arucos,
    extract_marker_candidates_from_roi,
    generate_synthetic_aruco_marker,
    get_predefined_dictionary,
)
from chess_irb120.aruco_node.piece_mapper import ArucoPieceMapper, ArucoPieceSpec

__all__ = [
    'ArUcoDetectorPipeline',
    'ArucoPieceMapper',
    'ArucoPieceSpec',
    'DetectedMarker',
    'analyze_and_classify_marker_4x4',
    'detect_and_analyze_all_arucos',
    'extract_marker_candidates_from_roi',
    'generate_synthetic_aruco_marker',
    'get_predefined_dictionary',
]
