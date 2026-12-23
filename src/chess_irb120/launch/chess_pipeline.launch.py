"""
Optional ROS 2 launch file for inspecting the full node graph (e.g. with rqt_graph).

Note: For interactive usage with [SPACE] key presses in separate terminals,
use the `./launch_chess.sh --mode <aruco|pieces> --camera <ip|mock>` script.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node

from chess_irb120 import config


def generate_launch_description() -> LaunchDescription:
    vision_mode_arg = DeclareLaunchArgument(
        'vision_mode',
        default_value=config.DEFAULT_VISION_MODE,
        description="Board state detection mode: 'aruco' or 'pieces'.",
    )
    camera_mode_arg = DeclareLaunchArgument(
        'camera_mode',
        default_value=config.DEFAULT_CAMERA_MODE,
        description="Capture mode for webcam_node: 'ip' or 'mock'.",
    )

    vision_mode = LaunchConfiguration('vision_mode')
    camera_mode = LaunchConfiguration('camera_mode')

    return LaunchDescription([
        vision_mode_arg,
        camera_mode_arg,
        Node(
            package='chess_irb120',
            executable='webcam_node',
            name='webcam_node',
            output='screen',
            parameters=[{'camera_mode': camera_mode}],
        ),
        Node(
            package='chess_irb120',
            executable='board_node',
            name='board_node',
            output='screen',
        ),
        Node(
            package='chess_irb120',
            executable='table_calib_node',
            name='table_calib_node',
            output='screen',
        ),
        Node(
            package='chess_irb120',
            executable='aruco_node',
            name='aruco_node',
            output='screen',
            condition=IfCondition(PythonExpression(["'", vision_mode, "' == 'aruco'"])),
        ),
        Node(
            package='chess_irb120',
            executable='pieces_node',
            name='pieces_node',
            output='screen',
            condition=IfCondition(PythonExpression(["'", vision_mode, "' == 'pieces'"])),
        ),
        Node(
            package='chess_irb120',
            executable='stockfish_node',
            name='stockfish_node',
            output='screen',
        ),
        Node(
            package='chess_irb120',
            executable='irb120_node',
            name='irb120_node',
            output='screen',
        ),
        Node(
            package='chess_irb120',
            executable='player_node',
            name='player_node',
            output='screen',
        ),
    ])
