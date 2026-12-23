import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'chess_irb120'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    package_data={
        'chess_irb120.aruco_node': ['*.json'],
    },
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='bolanowski',
    maintainer_email='bolanowski@todo.todo',
    description=(
        'ROS 2 Jazzy architecture for Human vs. ABB IRB 120 chess '
        'with computer vision (ArUco / real pieces) and Stockfish.'
    ),
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'webcam_node = chess_irb120.webcam_node.node:main',
            'board_node = chess_irb120.board_node.node:main',
            'aruco_node = chess_irb120.aruco_node.node:main',
            'pieces_node = chess_irb120.pieces_node.node:main',
            'stockfish_node = chess_irb120.stockfish_node.node:main',
            'irb120_node = chess_irb120.irb120_node.node:main',
            'player_node = chess_irb120.player_node.node:main',
            'table_calib_node = chess_irb120.table_calib_node.node:main',
            'web_bridge_node = chess_irb120.web_bridge_node.node:main',
        ],
    },
)
