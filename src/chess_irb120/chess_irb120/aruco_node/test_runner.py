"""
Standalone test script to validate the logic ported into `aruco_node`:
detects the 32 4x4 ArUco markers on a test image, maps each ID (0..31)
to its piece from `aruco_pieces_config.json`, and generates an annotated visual panel.

Usage:
    python3 -m chess_irb120.aruco_node.test_runner --image <image_path> --output <output.png>
"""

import argparse
from pathlib import Path
from typing import Optional

import cv2

from chess_irb120 import config
from chess_irb120.aruco_node.aruco_detector import detect_and_analyze_all_arucos
from chess_irb120.aruco_node.image_processing import load_image
from chess_irb120.aruco_node.piece_mapper import ArucoPieceMapper
from chess_irb120.aruco_node.visualization import render_aruco_verification_panel
from chess_irb120.common.console_style import (
    BOLD,
    GREEN,
    YELLOW,
    badge_info,
    badge_ok,
    hl_side,
    hl_square,
    hl_value,
    kv_line,
    node_tag,
    separator,
    style,
)


def run_aruco_image_test(
    image_path: Path,
    output_path: Optional[Path] = None,
) -> int:
    img_bgr = load_image(image_path)
    mapper = ArucoPieceMapper()
    markers, _ = detect_and_analyze_all_arucos(img_bgr, piece_mapper=mapper)
    unique_ids = len({m.id for m in markers})

    print(separator('=', 86))
    print(f"{badge_info('TEST')} {node_tag('aruco_node')} {style('ARUCO DETECTION AND MAPPING VALIDATION', BOLD)}")
    print(kv_line('Input image', f"{hl_value(image_path)} ({img_bgr.shape[1]}x{img_bgr.shape[0]})"))
    print(kv_line('JSON config', f"{mapper.config_path} ({len(mapper.pieces_by_id)} pieces defined)"))
    print(kv_line('Detected', f"{hl_value(len(markers))} markers ({hl_value(unique_ids)} unique IDs)"))
    print(separator('-', 86))
    print(
        style(
            f"{'ID':>3} | {'Code':^4} | {'FEN':^3} | {'Color':^6} | {'Square':^7} | "
            f"{'Piece Label':<24} | {'Conf':>6} | {'Ham':>3}",
            BOLD,
        )
    )
    print(separator('-', 86))
    for m in markers:
        conf_color = GREEN if m.confidence >= 0.85 else YELLOW
        conf_str = style(f'{m.confidence:6.3f}', conf_color)
        side_padded = f"{(m.piece_color or '?').upper():^6}"
        color_str = hl_side(m.piece_color or '?').replace(
            (m.piece_color or '?').strip().upper(),
            side_padded,
            1,
        )
        sq_str = hl_square(f"{(m.start_square or '-'):^7}")
        print(
            f"{m.id:3d} | {(m.piece_short_code or '?'):^4} | {m.fen_symbol or '?':^3} | "
            f"{color_str} | {sq_str} | "
            f"{(m.piece_label or 'Unknown'):<24} | {conf_str} | {m.hamming_distance:3d}"
        )
    print(separator('=', 86))

    if output_path is not None:
        panel_bgr = render_aruco_verification_panel(img_bgr, markers)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), panel_bgr)
        print(f"{badge_ok('SAVED')} Verification image saved to: {hl_value(output_path)}")

    return 0 if unique_ids == 32 else 1


def main() -> None:
    parser = argparse.ArgumentParser(description='ArUco detection and chess piece mapping test.')
    parser.add_argument(
        '--image',
        type=Path,
        default=config.ARUCO_SAMPLE_IMAGE_PATH,
        help='Path to the image containing the ArUco markers.',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=None,
        help='Optional path to save the annotated image with IDs and pieces.',
    )
    args = parser.parse_args()
    raise SystemExit(run_aruco_image_test(args.image, args.output))


if __name__ == '__main__':
    main()
