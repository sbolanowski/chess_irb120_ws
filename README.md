# `chess_irb120_ws` — Autonomous Human vs. ABB IRB 120 Chess Cell

![ROS 2 Jazzy](https://img.shields.io/badge/ROS%202-Jazzy%20Jalisco-22314E?style=flat-square&logo=ros&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x%20ArUco%20%2B%20HSV-5C3EE5?style=flat-square&logo=opencv&logoColor=white)
![Stockfish](https://img.shields.io/badge/Stockfish-UCI%2016-2E7D32?style=flat-square)
![ABB IRB 120](https://img.shields.io/badge/ABB-IRB%20120%20%C2%B7%20RAPID-FF000F?style=flat-square)
![Next.js](https://img.shields.io/badge/Next.js-14%20HMI-000000?style=flat-square&logo=nextdotjs&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-0F9D58?style=flat-square)

<table>
  <tr>
    <td valign="top">
      <p>
        A complete <strong>ROS 2 Jazzy Jalisco</strong> workspace (<code>ament_python</code>) for an autonomous robotic chess workcell where a human player competes against an industrial <strong>ABB IRB 120</strong> 6-DOF manipulator equipped with a pneumatic vacuum gripper.
      </p>
      <p><strong>Core Capabilities:</strong></p>
      <ul>
        <li><strong>Classical Computer Vision (OpenCV):</strong> 8-DOF projective board segmentation, glare-resistant HSV occupancy detection, and <strong>4×4 ArUco</strong> identification with 3D radial parallax compensation and Laplacian PSF deconvolution.</li>
        <li><strong>Direct 4-ArUco Metric Calibration:</strong> planar DLT homography mapping raw camera pixels <code>(u, v)</code> directly to robot base coordinates <code>(X<sub>B</sub>, Y<sub>B</sub>, Z<sub>B</sub>)</code> in millimeters from FlexPendant-probed markers (IDs <code>60..63</code>).</li>
        <li><strong>Strategic Decision Engine:</strong> native UCI subprocess interface with <strong>Stockfish 16</strong> generating 1-step (standard) and 2-step (capture-to-discard + move) motion payloads.</li>
        <li><strong>Real-Time Web HMI &amp; Docker Stack:</strong> Next.js 14 dashboard with zero-scroll tiling views (<code>OVERVIEW | VISION | ENGINE</code>), MJPEG streaming, and optional full-Docker ROS 2 deployment.</li>
        <li><strong>Industrial Robot Bridge:</strong> standalone pure-Python Windows TCP bridge linked to ABB IRC5 / RobotStudio <strong>RAPID</strong> socket servers.</li>
      </ul>
    </td>
    <td width="205" align="center" valign="middle">
      <img src="media/abb_table_setup.jpg" width="195" alt="ABB IRB 120 Physical Chess Workcell Setup" />
      <br />
      <sub><em>ABB IRB 120 workcell &amp; ArUco chess set.</em></sub>
    </td>
    <td width="205" align="center" valign="middle">
      <img src="media/videos/demo.gif" width="195" alt="ABB IRB 120 Live Chess Execution Demo" />
      <br />
      <sub><em>Autonomous robot execution demo.</em></sub>
    </td>
  </tr>
</table>

---

## Table of Contents

1. [How to Launch the Project](#1-how-to-launch-the-project)
   - [Prerequisites](#prerequisites)
   - [Environment Configuration (`.env`)](#environment-configuration-env)
   - [Option A: Native Launcher (`launch_chess.sh`) — Ubuntu + ROS 2 Jazzy](#option-a-native-launcher-launch_chesssh--ubuntu--ros-2-jazzy)
   - [Option B (Optional): Full or ROS-Only Docker Compose Stack](#option-b-optional-full-or-ros-only-docker-compose-stack)
   - [Option C: Declarative ROS 2 Launch (`ros2 launch`)](#option-c-declarative-ros-2-launch-ros2-launch)
   - [Starting the Windows Bridge & ABB RobotStudio Server](#starting-the-windows-bridge--abb-robotstudio-server)
2. [Directory Structure](#2-directory-structure)
3. [System Architecture & Execution Flow](#3-system-architecture--execution-flow)
   - [3.1 ROS 2 Nodes, Web HMI, and ABB Robot Bridge Architecture](#31-ros-2-nodes-web-hmi-and-abb-robot-bridge-architecture)
   - [3.2 Turn-Based Game Loop Sequence](#32-turn-based-game-loop-sequence)
4. [ROS 2 Nodes & Responsibilities](#4-ros-2-nodes--responsibilities)
5. [Web HMI Interface (Next.js 14 + `web_bridge_node`)](#5-web-hmi-interface-nextjs-14--web_bridge_node)
6. [4-ArUco Metric Calibration & Coordinate Pipeline](#6-4-aruco-metric-calibration--coordinate-pipeline)
7. [Windows TCP Bridge & ABB RobotStudio RAPID Modules](#7-windows-tcp-bridge--abb-robotstudio-rapid-modules)
   - [7.1 Windows TCP Bridge (`scripts/windows_robot_bridge.py`)](#71-windows-tcp-bridge-scriptswindows_robot_bridgepy)
   - [7.2 RobotStudio RAPID Modules (`scripts/robotstudio/`)](#72-robotstudio-rapid-modules-scriptsrobotstudio)
8. [Physical Workcell & Robot Execution Demos (Media)](#8-physical-workcell--robot-execution-demos-media)
9. [Testing, Validation & Expected vs. Obtained Results](#9-testing-validation--expected-vs-obtained-results)
   - [9.1 Automated Test Suite (`pytest`)](#91-automated-test-suite-pytest)
   - [9.2 Real-Image Vision Pipeline Validation (Expected vs. Obtained)](#92-real-image-vision-pipeline-validation-expected-vs-obtained)
   - [9.3 Synthetic Multi-Angle & Capture Pipeline Validation (Expected vs. Obtained)](#93-synthetic-multi-angle--capture-pipeline-validation-expected-vs-obtained)
   - [9.4 Visual Validation Evidence](#94-visual-validation-evidence)

---

## 1. How to Launch the Project

### Prerequisites

- **For Option A / C (Native Ubuntu Host or VM):**
  - **Ubuntu 24.04 Noble** with **ROS 2 Jazzy Jalisco** installed (`/opt/ros/jazzy/setup.bash`).
  - **Stockfish** installed on the system (`/usr/games/stockfish`, `/usr/bin/stockfish`, or `~/.local/bin/stockfish`).
  - Graphical terminal emulator (`gnome-terminal` or `x-terminal-emulator`) for the 5 interactive consoles (in headless environments nodes automatically launch in the background with logs in `log/`).
- **For Option B (Docker) & Web Dashboard:**
  - **Docker and Docker Compose** (runs on Linux, macOS, or Windows without installing ROS 2 Jazzy, OpenCV, or Stockfish locally).
- **For Physical Robot Execution:**
  - **Windows Host** with standard **Python 3** (no external packages required) and **ABB RobotStudio / IRC5 controller** executing the RAPID server on port `5020`.

### Environment Configuration (`.env`)

All FlexPendant-probed 4-ArUco coordinates, manual fine-tuning offsets (*trim*), IP camera URL, and network ports are configured in `chess_irb120_ws/.env` without recompiling the workspace:

```bash
cd chess_irb120_ws
cp .env.example .env
# Edit .env with your IP camera URL, Windows bridge host, and probed coordinates (ARUCO_60..63_ROBOT_X/Y_MM)
```

---

### Option A: Native Launcher (`launch_chess.sh`) — Ubuntu + ROS 2 Jazzy

[`launch_chess.sh`](launch_chess.sh) builds the workspace if needed, starts `board_node`, `table_calib_node`, and `web_bridge_node` (`:8090`) in the background, launches the Next.js Web HMI container (`http://localhost:3000`), and opens **5 interactive terminals** (`webcam_node`, `aruco_node`/`pieces_node`, `stockfish_node`, `irb120_node`, and `player_node`):

```bash
cd chess_irb120_ws
./launch_chess.sh [options]
```

| Flag | Allowed Values | Description | Default |
| :--- | :--- | :--- | :--- |
| `-m`, `--mode` | `aruco`, `pieces` | Vision branch used to estimate board state. | `aruco` |
| `-c`, `--camera` | `ip`, `mock` | Image source in `webcam_node`. | `mock` |
| `--ip` | `<URL / IP>` | Overrides `WEBCAM_IP_URL` for this session. | Value in `.env` |
| `--video` | `<video_path>` | Overrides the local video path in `mock` mode. | `media/mock_chess_2.mp4` |
| `-b`, `--build` | — | Forces a prior build with `colcon build --symlink-install`. | `false` |
| `-t`, `--tabs` | — | Groups the 5 consoles as tabs in a single window. | `false` |
| `--no-front` | — | Skips starting/restarting the Next.js Docker container. | `false` |
| `--kill-nodes` | — | Stops only the game nodes, keeping `web_bridge_node` and Docker running. | `false` |
| `-k`, `--kill` | — | Stops all ROS 2 nodes, `web_bridge_node`, and the dashboard Docker container. | `false` |
| `-h`, `--help` | — | Prints CLI option help and exits. | — |

```bash
# 1. ArUco mode with simulated video + Docker Web HMI (local testing)
./launch_chess.sh --mode aruco --camera mock

# 2. ArUco mode with local-network IP camera and tabbed terminals
./launch_chess.sh --mode aruco --camera ip --ip http://192.168.1.50:8080/video --tabs

# 3. Markerless pieces branch with IP camera
./launch_chess.sh --mode pieces --camera ip --ip http://192.168.1.50:8080/video

# 4. Force workspace rebuild before launching
./launch_chess.sh --mode aruco --camera mock --build

# 5. Stop everything (ROS 2 nodes + web_bridge_node + Docker front container)
./launch_chess.sh --kill
```

---

### Option B (Optional): Full or ROS-Only Docker Compose Stack

You can launch the entire ROS 2 Jazzy stack (all 8 nodes, OpenCV, Stockfish 16, and `web_bridge_node` on `:8090`) together with the Next.js Web HMI (`:3000`) using the root [`Dockerfile`](Dockerfile), [`docker/entrypoint.sh`](docker/entrypoint.sh), and [`docker-compose.yml`](docker-compose.yml):

```bash
cd chess_irb120_ws

# 1. Full stack: ROS 2 Jazzy nodes + Next.js Web HMI (defaults: aruco + mock)
docker compose up --build

# 2. Full stack in background (detached)
docker compose up -d --build

# 3. Full stack with live IP camera and ArUco mode
VISION_MODE=aruco CAMERA_MODE=ip WEBCAM_IP_URL=http://192.168.1.50:8080/video docker compose up -d --build

# 4. Launch ONLY the ROS 2 Jazzy nodes container (without Next.js front)
docker compose up --build ros2-chess

# 5. Stop and remove containers
docker compose down
```

| Environment Variable | Allowed Values / Format | Description | Default |
| :--- | :--- | :--- | :--- |
| `VISION_MODE` | `aruco`, `pieces` | Selects `aruco_node` or `pieces_node`. | `aruco` |
| `CAMERA_MODE` | `mock`, `ip` | Selects local mock video or IP camera stream. | `mock` |
| `WEBCAM_IP_URL` | `<URL>` | IP camera stream URL (also read from `.env`). | Value in `.env` |
| `MOCK_VIDEO_PATH` | `<container path>` | Optional override for mock video (e.g. `/ws/media/mock_chess_2.mp4`). | Default in `config.py` |
| `WEB_BRIDGE_PORT` | `<port>` | HTTP/MJPEG port exposed by `web_bridge_node`. | `8090` |
| `FRONTEND_PORT` | `<port>` | HTTP port exposed by the Next.js Web HMI. | `3000` |
| `ROS_DOMAIN_ID` | `<int>` | ROS 2 DDS domain ID inside the container. | `0` |

- **Persisted Volumes:** `./media → /ws/media`, `./table_calibration.json → /ws/table_calibration.json`, and `./log → /ws/log`.
- **Runtime `.env` Loading:** `.env` is injected via `env_file` at container start — edit calibration numbers or camera IP without rebuilding the image.
- **Connecting to Windows Bridge from Docker:** set `WINDOWS_BRIDGE_HOST=host.docker.internal` (same host) or the Windows host LAN IP in `.env`.

```bash
# Stream real-time logs from all containerized ROS 2 nodes
docker compose logs -f ros2-chess

# Open an interactive ROS 2 Jazzy shell inside the running container
docker compose exec ros2-chess bash

# Run the automated pytest suite inside the ROS 2 Jazzy container
docker compose run --rm ros2-chess pytest src/chess_irb120/test/ -v
```

---

### Option C: Declarative ROS 2 Launch (`ros2 launch`)

For inspecting the node graph (e.g. with `rqt_graph`) or launching natively without spawning separate terminal windows:

```bash
cd chess_irb120_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash

# Native declarative launch
ros2 launch chess_irb120 chess_pipeline.launch.py vision_mode:=aruco camera_mode:=mock

# Or inside Docker
docker compose run --rm --service-ports ros2-chess ros2-launch
```

---

### Starting the Windows Bridge & ABB RobotStudio Server

For physical (or RobotStudio virtual controller) execution, start the robot side **before** clicking **START** in the Web HMI (`http://localhost:3000`):

1. **ABB IRC5 / RobotStudio:** Load [`scripts/robotstudio/ABB_IRB120_SocketServer.mod`](scripts/robotstudio/ABB_IRB120_SocketServer.mod), verify `ROBOT_LOCAL_IP` (`192.168.125.1`) and `ROBOT_PORT` (`5020`), and start `main_G4()`.
2. **Windows Host (PowerShell):** Run the TCP bridge linking ROS 2 (`:5005`) to RAPID (`:5020`):
   ```powershell
   python scripts\windows_robot_bridge.py --port 5005 --robot-ip 192.168.125.1 --robot-port 5020 --verbose
   ```
3. **Web Dashboard:** Open **`http://localhost:3000`** and click **START** (or press `[SPACE]` in `[1/5] WEBCAM` when using Option A).

---

## 2. Directory Structure

```text
chess_irb120_ws/
├── .dockerignore                           # Docker build context exclusions for the ROS 2 image
├── .env                                    # Active local config (ArUcos 60..63, trim, IP camera, ports)
├── .env.example                            # Documented environment variable template
├── .gitignore                              # Ignores build/install/log/cache (keeps demo media tracked)
├── Dockerfile                              # Optional ROS 2 Jazzy + OpenCV + Stockfish container image
├── docker-compose.yml                      # Full Docker stack (ros2-chess :8090 + chess-front :3000)
├── docker/
│   └── entrypoint.sh                       # Container entrypoint (start-stack, ros2-launch, or custom shell)
├── launch_chess.sh                         # Native ROS 2 launcher (8 nodes) + Next.js Docker Dashboard
├── table_calibration.json                  # Persistent cache of the latest valid H_cam_to_robot homography
├── README.md                               # Technical documentation
├── media/
│   ├── abb_table_setup.jpg                 # Physical ABB IRB 120 chess workcell photo
│   ├── hmi_dashboard.png                   # Next.js Web HMI live screenshot (32 pieces + Stockfish move)
│   └── videos/
│       ├── demo.gif                        # Animated vertical demo of autonomous robot execution
│       ├── demo_pick_n_place.gif           # Animated preview: single pick-and-place motion
│       ├── demo_capture_graveyard.gif      # Animated preview: 2-step capture (discard + move)
│       ├── DEMO_abb_pick_n_place.mp4       # Full-HD vertical clip: single piece pick-and-place motion
│       └── DEMO_abb_piece_to_cementery.mp4 # Full-HD vertical clip: 2-step capture (discard + piece move)
├── front/                                  # Web HMI Dashboard (Next.js 14 + React 18 + Tailwind + Docker)
│   ├── Dockerfile                          # Production image based on node:20-alpine (:3000)
│   ├── docker-compose.yml                  # Standalone front container config
│   ├── package.json                        # Node / TypeScript / Tailwind / lucide-react dependencies
│   └── src/
│       ├── app/
│       │   ├── layout.tsx                  # Root layout and HTML metadata
│       │   ├── globals.css                 # Matte dark theme (#030706 + #2BFFB2 accents)
│       │   └── page.tsx                    # 3-column zero-scroll workspace, /api/state polling & actions
│       └── components/
│           ├── HeaderBar.tsx               # Brand, phase badge, OVERVIEW|VISION|ENGINE switcher, status
│           ├── HudWindow.tsx               # Reusable window frame with maximize/restore (ESC)
│           ├── WebcamLivePanel.tsx         # Live MJPEG camera viewer + ROS 2 / Direct IP toggle
│           ├── VisionQuadPanel.tsx         # Rectified 800×800 view & interactive 8×8 Digital Board
│           ├── ControlPanel.tsx            # Action dock (START, HUMAN MOVE, RELEASE ROBOT, STOP/RESTART)
│           └── StockfishPanel.tsx          # Tabbed engine panel (MOVE | HISTORY | FEN)
├── scripts/
│   ├── windows_robot_bridge.py             # Windows Host TCP bridge (pure Python: ROS :5005 <-> RAPID :5020)
│   └── robotstudio/                        # ABB RobotStudio RAPID server modules (.mod)
│       ├── ABB_IRB120_SocketServer.mod     # [ACTIVE] 80-byte fixed-frame TCP server (:5020)
│       ├── ChessTCP.mod                    # Alternative high-level piece-name & board-index server (:5000)
│       ├── PickPlaceServer.mod             # Delimited Cartesian pick-and-place TCP server (:5001)
│       ├── MoveFromPython.mod              # Minimal single-point MoveL Cartesian test server (:5001)
│       └── PositionSocketModule.mod        # TCP pose query utility returning x,y,z,q1..q4 (:5000)
└── src/
    └── chess_irb120/
        ├── package.xml                     # ROS 2 Jazzy package manifest (ament_python)
        ├── setup.py                        # Entry points for all 9 ROS 2 console scripts
        ├── launch/
        │   └── chess_pipeline.launch.py    # Declarative ROS 2 launch file
        ├── chess_irb120/
        │   ├── config.py                   # Centralized config, .env loading, heights, and topic names
        │   ├── robot_params.py             # ABB IRB 120 DH parameters, joint limits, and reach constants
        │   ├── common/
        │   │   ├── board_utils.py          # FEN <-> square map, castling/e.p. sanitization, ASCII board
        │   │   ├── console_style.py        # Semantic ANSI terminal formatting
        │   │   ├── keyboard_utils.py       # Non-blocking [SPACE] key listener in cbreak mode
        │   │   └── table_calibrator.py     # Direct 4-ArUco DLT calibrator + trim + 580 mm reach check
        │   ├── webcam_node/                # [Node 1] Zero-lag IP camera / mock video + preview stream
        │   ├── board_node/                 # [Node 2] Locked 8-DOF homography, 800×800 warp, HSV occupancy
        │   ├── table_calib_node/           # [CAL] Continuous ArUco 60..63 calibration & JSON cache
        │   ├── aruco_node/                 # [Node 3A] 4×4 ArUco + PSF + 3D parallax + FEN + 2×2 panel
        │   ├── pieces_node/                # [Node 3B] Modular gateway for markerless CV branch
        │   ├── stockfish_node/             # [Node 4] Native Stockfish UCI engine + 1/2-motion DTO
        │   ├── irb120_node/                # [Node 5] Pixel -> Robot XYZ mm conversion + Windows TCP client
        │   ├── player_node/                # [Node 6] Human turn confirmation & next-frame capture trigger
        │   └── web_bridge_node/            # [Node 7] Multi-threaded HTTP/REST & MJPEG bridge (:8090)
        └── test/
            ├── img/                        # Real test images (test_aruco.jpg, test_2.jpg, test_3.jpg)
            ├── results/                    # Generated dashboards, logs, JSONs, and synthetic stages
            └── test_*.py                   # 8 automated pytest suites (38 test cases total)
```

---

## 3. System Architecture & Execution Flow

### 3.1 ROS 2 Nodes, Web HMI, and ABB Robot Bridge Architecture

```mermaid
flowchart TD
    subgraph DOCKER["Web HMI Container (front/ :3000)"]
        NEXT["Next.js 14 Dashboard<br>OVERVIEW · VISION · ENGINE"]
    end

    subgraph ROS2["ROS 2 Jazzy Stack (Native Ubuntu or Docker ros2-chess)"]
        BRIDGE["web_bridge_node<br>HTTP/REST + MJPEG (:8090)"]
        WEBCAM["webcam_node [1/5]<br>IP Camera / Mock Video"]
        BOARD["board_node (background)<br>8-DOF Homography + HSV"]
        CALIB["table_calib_node (background)<br>4 Table ArUcos (60..63)"]
        ARUCO["aruco_node [2/5]<br>ArUco 0..31 + Parallax + FEN"]
        PIECES["pieces_node [2/5]<br>Markerless Branch (--mode pieces)"]
        SF["stockfish_node [3/5]<br>UCI Engine + 1..2 Motions DTO"]
        IRB["irb120_node [4/5]<br>TableCalibrator XYZ + TCP Client"]
        PLAYER["player_node [5/5]<br>Human Turn Manager"]
    end

    subgraph WIN["Windows Host + ABB Cell"]
        WBRIDGE["windows_robot_bridge.py<br/>TCP :5005 / RAPID :5020"]
        ROBOT["ABB IRB 120 / RobotStudio<br/>ABB_IRB120_SocketServer.mod"]
    end

    NEXT <-->|"REST :8090 + MJPEG"| BRIDGE
    BRIDGE -->|"/chess/web_command"| WEBCAM
    BRIDGE -->|"/chess/web_command"| IRB
    BRIDGE -->|"/chess/web_command"| PLAYER

    WEBCAM -->|"/chess/raw_image"| BOARD
    WEBCAM -->|"/chess/raw_image"| CALIB
    WEBCAM -.->|"/chess/webcam_preview"| BRIDGE

    BOARD -->|"/chess/board_homography<br>+ /chess/board_metadata"| ARUCO
    BOARD -->|"/chess/board_homography<br>+ /chess/board_metadata"| PIECES
    CALIB -->|"/chess/table_calibration"| IRB

    ARUCO -->|"/chess/board_state (FEN)"| SF
    PIECES -->|"/chess/board_state (FEN)"| SF
    SF -->|"/chess/best_move"| IRB
    IRB -->|"/chess/robot_move_done"| PLAYER
    IRB -.->|"/chess/robot_move_done"| SF
    PLAYER -->|"/chess/capture_trigger"| WEBCAM

    IRB <-->|"TCP :5005 (JSON / DONE)"| WBRIDGE
    WBRIDGE <-->|"TCP :5020 (80 B MOVE / 4 B ACK)"| ROBOT
```

### 3.2 Turn-Based Game Loop Sequence

```mermaid
sequenceDiagram
    actor Op as Operator (Web HMI / Terminal)
    participant W as webcam_node
    participant B as board_node + table_calib
    participant V as aruco_node (or pieces_node)
    participant S as stockfish_node
    participant R as irb120_node
    participant WIN as windows_robot_bridge.py
    participant ABB as ABB IRB 120 (RAPID)
    participant P as player_node

    Note over Op,W: Turn 1 - Start and Calibration
    Op->>W: Click START or press SPACE
    W->>B: /chess/raw_image
    B->>B: Lock 8-DOF homography + detect table ArUcos 60..63
    B-->>R: /chess/table_calibration (H_cam_to_robot)
    B->>V: /chess/board_homography + /chess/board_metadata
    V->>S: /chess/board_state (FEN + raw pixels + heights)
    S->>R: /chess/best_move (1 or 2 sub-motions)

    Note over R,ABB: Physical Execution on ABB IRB 120
    R->>WIN: TCP :5005 - JSON with XYZ (mm) and piece heights
    loop For each sub-motion (eliminate if capture, then move)
        WIN->>ABB: TCP :5020 - 80-byte MOVE frame (x0, y0, h to xd, yd, h)
        ABB-->>WIN: DONE (4-byte ACK, robot back at Home)
    end
    WIN-->>R: JSON status DONE (success=true)
    R->>P: /chess/robot_move_done
    R-->>S: /chess/robot_move_done

    Note over Op,P: Human Turn (White)
    Op->>Op: Makes physical move on the board
    Op->>P: Click HUMAN MOVE or press SPACE
    P->>W: /chess/capture_trigger (triggers Turn N+1)
```

---

## 4. ROS 2 Nodes & Responsibilities

| # | Node | Mode | Subscribed Topics | Published Topics | Primary Responsibility |
| :-: | :--- | :---: | :--- | :--- | :--- |
| **1** | [`webcam_node`](src/chess_irb120/chess_irb120/webcam_node) | Terminal `[1/5]` | `/chess/capture_trigger`<br>`/chess/web_command` | `/chess/raw_image`<br>`/chess/webcam_preview` | Zero-lag IP stream acquisition (with auto-reconnect) or mock video playback, plus continuous live preview. |
| **2** | [`board_node`](src/chess_irb120/chess_irb120/board_node) | Background | `/chess/raw_image` | `/chess/board_homography`<br>`/chess/board_metadata`<br>`/chess/board_visualization` | Detects and locks the 8-DOF board homography, warps to 800×800 px, and computes glare-resistant 8×8 HSV occupancy. |
| **CAL** | [`table_calib_node`](src/chess_irb120/chess_irb120/table_calib_node) | Background | `/chess/raw_image` | `/chess/table_calibration`<br>`/chess/table_calib_visualization` | Detects table ArUco markers `60..63`, solves $H_{\text{cam}\to\text{robot}}$, and persists calibration to `table_calibration.json`. |
| **3A** | [`aruco_node`](src/chess_irb120/chess_irb120/aruco_node) | Terminal `[2/5]` | `/chess/raw_image`<br>`/chess/board_homography`<br>`/chess/board_metadata` | `/chess/board_state`<br>`/chess/aruco_visualization` | Detects piece ArUcos (`0..31`) in a padded ROI, applies PSF recovery & 3D parallax correction, and publishes sanitized FEN + raw pixel coordinates. |
| **3B** | [`pieces_node`](src/chess_irb120/chess_irb120/pieces_node) | Terminal `[2/5]` | `/chess/board_homography`<br>`/chess/board_metadata` | `/chess/board_state` | Modular gateway for markerless piece classification (`--mode pieces`). |
| **4** | [`stockfish_node`](src/chess_irb120/chess_irb120/stockfish_node) | Terminal `[3/5]` | `/chess/board_state`<br>`/chess/robot_move_done` | `/chess/best_move` | Drives Stockfish via native UCI subprocess, tracks full chess rules (castling, en passant, promotion, captures), and emits 1- or 2-step `motions` DTOs. |
| **5** | [`irb120_node`](src/chess_irb120/chess_irb120/irb120_node) | Terminal `[4/5]` | `/chess/raw_image`<br>`/chess/best_move`<br>`/chess/table_calibration`<br>`/chess/web_command` | `/chess/robot_move_done` | Projects $(u,v) \to (X_B, Y_B, Z_B)$ in mm via `TableCalibrator`, validates 580 mm reach, sends JSON over TCP `:5005`, and supports manual `[SPACE]` / Web release. |
| **6** | [`player_node`](src/chess_irb120/chess_irb120/player_node) | Terminal `[5/5]` | `/chess/robot_move_done`<br>`/chess/web_command` | `/chess/capture_trigger` | Manages the human turn confirmation (`[SPACE]` or Web HMI) and triggers the next camera capture. |
| **7** | [`web_bridge_node`](src/chess_irb120/chess_irb120/web_bridge_node) | Background | All state, vision, and calibration topics | `/chess/web_command`<br>`/chess/capture_trigger` | Multi-threaded HTTP/REST + MJPEG bridge (`:8090`) serving the Next.js HMI and executing `--kill-nodes` / relaunch commands. |

### Vision & Decision Highlights

- **Board Segmentation (`board_node`):** `BoardQuadLocator` segments wood in HSV using a $45\times 45$ elliptical bridge and two-pass `fitLine(DIST_L1)` fitting immune to tall corner pieces; `GridFitter` optimizes the 9 grid lines across 16 wood--wood edge bands (2 passes) and locks `BoardGeometry`; `OccupancyDetector` classifies occupancy and piece color (`W`/`B`) via relative ratios $r_S, r_V$ per square parity.
- **4×4 ArUco Pipeline (`aruco_node`):** warps with outer padding (`0.60` to `1.15` squares at $200\text{ px/square}$) to prevent clipping tall peripheral pieces, combines grayscale + CLAHE sweeps with HSV-guided focused recovery and **2D Laplacian deconvolution (PSF)**, compensates **3D radial parallax** ($\mathbf{b} = \mathbf{t} - \alpha(\mathbf{t} - \mathbf{n})$), auto-orients board rotation, and sanitizes castling / en passant flags before publishing FEN.
- **Engine & Rules (`stockfish_node`):** communicates over `subprocess.Popen` with Stockfish (default: Human = White, Robot = Black). On captures it emits two sequential sub-motions (`eliminate` → discard zone, then `move` → target square) enriched with ArUco ID, piece height (`133..157 mm`), and raw camera pixels $(u, v)$.

---

## 5. Web HMI Interface (Next.js 14 + `web_bridge_node`)

The web dashboard in [`front/`](front) runs at **`http://localhost:3000`** with a clean dark matte interface (`#030706` + `#2BFFB2` accents), zero-scroll desktop layout, responsive mobile stacking, and per-window maximize/restore (`ESC`):

![ABB IRB 120 Next.js Web HMI Dashboard](media/hmi_dashboard.png)
<sub><em>Live Web HMI in <code>OVERVIEW</code> mode: <code>01 LIVE CAMERA</code>, <code>02 RECTIFIED BOARD</code> (800×800 occupancy), <code>03 DIGITAL BOARD</code> (32 pieces with <code>d7 → d5</code> move highlighted), Action Dock, and <code>04 STOCKFISH</code> robot XYZ telemetry.</em></sub>

- **Three Workspace Layouts (`HeaderBar`):** `OVERVIEW` (3-column balanced view: Live Camera + Rectified Board on the left, 8×8 Digital Board + Action Dock in the center, Stockfish Engine on the right), `VISION` (expanded camera and rectified board focus), and `ENGINE` (expanded board and Stockfish telemetry).
- **Action Dock (`ControlPanel`):** `START`, `HUMAN MOVE`, `RELEASE ROBOT`, and `STOP` / `RESTART` plus a single-line real-time event status bar.
- **Tabbed Engine Panel (`StockfishPanel`):** switches cleanly between `MOVE` (UCI move, piece height, and per-step pixel/robot XYZ coordinates), `HISTORY` (session move log with completion status), and `FEN` (active/previous FEN with one-click copy).

### REST API & MJPEG Endpoints (`:8090`)

| Method | Endpoint | Format | Description |
| :---: | :--- | :---: | :--- |
| `GET` | `/api/state` | JSON | Full workspace state: phase, `.env`, calibration, FEN, Stockfish, and move history (800 ms polling). |
| `GET` | `/api/health` | JSON | Container health check (`{"ok": true, "service": "web_bridge_node"}`). |
| `GET` | `/api/stream/webcam` | MJPEG | Live webcam stream (`?overlay=true` draws ArUco calibration overlay). |
| `GET` | `/api/frame/webcam` | JPEG | Latest static webcam frame. |
| `GET` | `/api/frame/rectified` | JPEG | Annotated 800×800 px rectified board with piece occupancy (also `/api/stream/rectified`). |
| `GET` | `/api/frame/vision` | JPEG | Composite 2×2 vision panel (also `/api/stream/vision`). |
| `POST` | `/api/action/start` | JSON | Publishes `start_game` to `/chess/web_command` (`webcam_node`). |
| `POST` | `/api/action/human-done` | JSON | Publishes `player_move_done` to `/chess/web_command` (`player_node`). |
| `POST` | `/api/action/robot-done` | JSON | Publishes `robot_move_done` to `/chess/web_command` (`irb120_node`). |
| `POST` | `/api/action/kill` | JSON | Runs `./launch_chess.sh --kill-nodes` (stops game nodes while keeping bridge alive). |
| `POST` | `/api/action/relaunch` | JSON | Relaunches `./launch_chess.sh --no-front` from the `STOPPED` state. |

---

## 6. 4-ArUco Metric Calibration & Coordinate Pipeline

In [`table_calibrator.py`](src/chess_irb120/chess_irb120/common/table_calibrator.py), four table fiducial markers (`DICT_4X4_100`, IDs **`60, 61, 62, 63`**) surround the play area within the ABB IRB 120 reach envelope ($R_{\max} = 580\text{ mm}$). Their centers are directly probed with the suction-cup TCP via the FlexPendant and saved in `.env`:

$$
s \begin{bmatrix} X_B \\ Y_B \\ 1 \end{bmatrix} = H_{\text{cam} \to \text{robot}} \begin{bmatrix} u \\ v \\ 1 \end{bmatrix}
$$

$$
X_{\text{robot}} = X_B + \Delta X_{\text{trim}}, \qquad Y_{\text{robot}} = Y_B + \Delta Y_{\text{trim}}, \qquad Z_{\text{robot}} = Z_{\text{table}} + \Delta z(h_{\text{piece}}) + \Delta Z_{\text{trim}}
$$

- **Configured Piece Heights (`config.py` / `aruco_pieces_config.json`):** Pawn `133 mm`, Rook `139 mm`, Knight `143 mm`, Bishop `147 mm`, Queen `148 mm`, King `157 mm`.
- **Live Fine-Tuning Offsets (`.env`):** `CALIBRATION_TRIM_X_MM`, `CALIBRATION_TRIM_Y_MM`, and `CALIBRATION_TRIM_Z_MM` compensate millimeter offsets at runtime without recalibrating.
- **Board Rotation Invariance:** the board can be freely shifted or rotated inside the `60..63` quad; $H_{\text{cam}\to\text{robot}}$ is cached to [`table_calibration.json`](table_calibration.json).

### Unified Motion DTO (`motions`)

Simple moves emit `num_motions = 1` (`motion_type: "move"`). Captures emit `num_motions = 2` (`eliminate` to `DISCARD_ZONE_XYZ_MM = [200.0, -250.0, 40.0] mm`, followed by `move`):

```json
{
  "uci_move": "d5e4",
  "is_capture": true,
  "num_motions": 2,
  "motions": [
    {
      "motion_index": 1,
      "motion_type": "eliminate",
      "piece_name": "White Pawn",
      "piece_type": "P",
      "piece_height_mm": 133.0,
      "from_square": "e4",
      "to_square": "discard",
      "from_robot_xyz_mm": [359.6, 34.57, 254.28],
      "to_robot_xyz_mm": [200.0, -250.0, 40.0]
    },
    {
      "motion_index": 2,
      "motion_type": "move",
      "piece_name": "Black Knight",
      "piece_type": "N",
      "piece_height_mm": 143.0,
      "from_square": "d5",
      "to_square": "e4",
      "from_robot_xyz_mm": [311.83, 52.08, 259.28],
      "to_robot_xyz_mm": [359.6, 34.57, 187.78]
    }
  ]
}
```

---

## 7. Windows TCP Bridge & ABB RobotStudio RAPID Modules

### 7.1 Windows TCP Bridge (`scripts/windows_robot_bridge.py`)

[`scripts/windows_robot_bridge.py`](scripts/windows_robot_bridge.py) (standalone pure Python 3, zero external dependencies) connects the ROS 2 stack (`irb120_node`) to the ABB controller in **real mode**:

1. **Persistent RAPID Client (`--robot-ip 192.168.125.1`, `--robot-port 5020`):** connects before accepting ROS moves, sends fixed **80-byte** ASCII frames (`MOVE;x0;y0;z0;xd;yd;zd;` or `END_GAME;`), and waits for an exact **4-byte** ACK (`DONE`, `BYEE`, or `FAIL`).
2. **ROS 2 TCP Server (`--host 0.0.0.0`, `--port 5005`):** receives newline-delimited JSON payloads from `irb120_node`, resolves piece height hierarchically (`resolve_piece_height`), executes 1 or 2 sequential RAPID moves waiting for `DONE` after each, and responds `{"status": "DONE", "success": true, ...}` to ROS 2.
3. **Graceful Shutdown:** pressing **`ESC`** (Windows `msvcrt`) or `Ctrl+C` transmits `END_GAME;`, waits for `BYEE`, and closes both sockets cleanly.

| CLI Flag | Default | Description |
| :--- | :---: | :--- |
| `--host` / `--port` | `0.0.0.0` / `5005` | Listening interface and TCP port for `irb120_node`. |
| `--robot-ip` / `--robot-port` | `192.168.125.1` / `5020` | ABB IRC5 / RobotStudio RAPID server address and port. |
| `--robot-timeout` | `180.0` | Timeout (s) per RAPID command exchange. |
| `--default-piece-height` | `133.0` | Fallback piece height (mm) if omitted from JSON. |
| `--z-includes-piece-height` | `False` | Prevents duplicating piece height when ROS already adds it to `Z`. |
| `--verbose` | `False` | Logs full incoming JSON payloads to the console. |

---

### 7.2 RobotStudio RAPID Modules (`scripts/robotstudio/`)

The [`scripts/robotstudio/`](scripts/robotstudio) directory contains the active production RAPID TCP server plus four auxiliary / legacy modules developed during workcell commissioning and testing:

| Module File | Status | Port | Entry Procedure | Wire Protocol & Commands | Purpose |
| :--- | :---: | :---: | :--- | :--- | :--- |
| [`ABB_IRB120_SocketServer.mod`](scripts/robotstudio/ABB_IRB120_SocketServer.mod) | **Active Production** | `5020` | `main_G4()` | **Fixed 80-byte ASCII frame** (`MOVE;x1;y1;z1;x2;y2;z2;` or `END_GAME;`) → **4-byte ACK** (`DONE` / `BYEE` / `FAIL`). | Primary production server paired with `windows_robot_bridge.py`. Computes a horizontal safety plane (`max(z1, z2) + 100 mm`), executes vertical pick/transit/place with vacuum gripper (`DO_Vacuum`), and returns to `pHome_Gr4`. |
| [`ChessTCP.mod`](scripts/robotstudio/ChessTCP.mod) | Alternative / Board-Indexed | `5000` | `start_server()` | Comma-separated 8-field command: `MOVE,<PIECE>,<x0>,<y0>,<xd>,<yd>,<TRUE\|FALSE>,<CAPTURED\|NONE>` → `MOVE COMPLETED` or `ERROR: ...`. | Self-contained board-grid server with built-in square spacing (`43 mm`), piece heights (`H_PAWN..H_KING`), and automatic graveyard slot indexing (`pGraveyard` with `50 mm` step). |
| [`PickPlaceServer.mod`](scripts/robotstudio/PickPlaceServer.mod) | Prototype / Delimited | `5001` | `main_G4()` | `;`-delimited stream (max 80 chars): `MOVE,x0,y0,z0,xd,yd,zd;`, `END_MOVE;`, `END_GAME;` → `READY;`, `END_MOVE;`, `END_GAME;`, or `ERROR_*;`. | Early Cartesian pick-and-place prototype using byte-by-byte delimited TCP reception and fixed safety height `Z_SAFETY := 250 mm`. |
| [`MoveFromPython.mod`](scripts/robotstudio/MoveFromPython.mod) | Calibration / Test | `5001` | `start_board_module()` | Fixed-width command `MOVE` + three 12-char floats (`X`, `Y`, `Z`) → `OK;` or `ERROR:*;`. | Minimal linear jog test module (`MoveL`) preserving current TCP orientation with workspace bounds checks (`[-1000, 1000]` XY, `[0, 1000]` Z). |
| [`PositionSocketModule.mod`](scripts/robotstudio/PositionSocketModule.mod) | Utility | `5000` | `start_comms()` | `POSITION` → `x,y,z,q1,q2,q3,q4;` / `END` → closes session. | Diagnostic utility for streaming live TCP Cartesian pose and quaternion (`CRobT`) to Python during calibration. |

> **Controller I/O Note:** The RAPID modules reference `DO_Vacuum` for the pneumatic suction-cup digital output. Ensure `DO_Vacuum` matches the digital output signal name configured in your ABB IRC5 controller (`EIO.cfg`).

---

## 8. Physical Workcell & Robot Execution Demos (Media)

The physical demos below were recorded on the real **ABB IRB 120** cell executing trajectories commanded via the ROS 2 → Windows TCP Bridge → `ABB_IRB120_SocketServer.mod` pipeline. Because the clips are portrait-oriented (`9:16`), they are presented side-by-side alongside their trajectory stages:

<table>
  <tr>
    <td valign="top" width="60%">
      <h4>Demo 1 — Standard Pick &amp; Place Motion (1 Sub-Motion)</h4>
      <p>Executes a single <code>motion_type: "move"</code> command from origin square to destination square:</p>
      <ol>
        <li><strong>Approach:</strong> <code>MoveJ</code> to safe clearance plane above origin (<code>Z<sub>safe</sub> = Z<sub>pick</sub> + 100 mm</code>).</li>
        <li><strong>Pick:</strong> slow vertical <code>MoveL</code> descent (<code>v50, fine</code>) to piece top height, activate vacuum (<code>DO_Vacuum = 1</code>), and vertical retract.</li>
        <li><strong>Horizontal Transit &amp; Place:</strong> linear horizontal transit at <code>Z<sub>safe</sub></code>, vertical descent to target square, release vacuum (<code>DO_Vacuum = 0</code>), retract, and return to <code>pHome_Gr4</code>.</li>
        <li><strong>Handshake:</strong> RAPID replies <code>DONE</code> (4 bytes) to Windows, unlocking the human player's turn.</li>
      </ol>
      <p>Direct file: <a href="media/videos/DEMO_abb_pick_n_place.mp4"><code>media/videos/DEMO_abb_pick_n_place.mp4</code></a></p>
    </td>
    <td align="right" valign="middle" width="40%">
      <a href="media/videos/DEMO_abb_pick_n_place.mp4">
        <img src="media/videos/demo_pick_n_place.gif" width="230" alt="ABB IRB 120 Pick and Place Demo" />
      </a>
      <br />
      <sub><em>Click preview to open full MP4 clip.</em></sub>
    </td>
  </tr>
  <tr>
    <td valign="top" width="60%">
      <h4>Demo 2 — Composite Capture Motion: Graveyard Removal + Move (2 Sub-Motions)</h4>
      <p>Executes a 2-step capture payload (<code>is_capture: true</code>, <code>num_motions: 2</code>) seamlessly within a single robot turn:</p>
      <ol>
        <li><strong>Step 1 (<code>eliminate</code>):</strong> Picks up the captured opponent piece at the target square using its individual physical height (<code>captured_piece_height_mm</code>), transports it to the lateral discard zone (<code>DISCARD_ZONE_XYZ_MM</code>), releases it, and confirms <code>DONE</code>.</li>
        <li><strong>Step 2 (<code>move</code>):</strong> Immediately receives the second 80-byte <code>MOVE</code> frame, picks the attacking piece at the origin square with its own height (<code>piece_height_mm</code>), places it on the newly cleared destination square, and returns to <code>pHome_Gr4</code>.</li>
        <li><strong>Turn Completion:</strong> Windows sends final <code>{"status": "DONE"}</code> to <code>irb120_node</code> only after both physical sub-motions finish.</li>
      </ol>
      <p>Direct file: <a href="media/videos/DEMO_abb_piece_to_cementery.mp4"><code>media/videos/DEMO_abb_piece_to_cementery.mp4</code></a></p>
    </td>
    <td align="right" valign="middle" width="40%">
      <a href="media/videos/DEMO_abb_piece_to_cementery.mp4">
        <img src="media/videos/demo_capture_graveyard.gif" width="230" alt="ABB IRB 120 Composite Capture to Graveyard Demo" />
      </a>
      <br />
      <sub><em>Click preview to open full MP4 clip.</em></sub>
    </td>
  </tr>
</table>

---

## 9. Testing, Validation & Expected vs. Obtained Results

### 9.1 Automated Test Suite (`pytest`)

Run the full test suite natively or inside the ROS 2 Docker container:

```bash
# Native (after sourcing install/setup.bash, or with PYTHONPATH=src/chess_irb120)
pytest src/chess_irb120/test/ -v

# Inside Docker (includes rclpy + Stockfish)
docker compose run --rm ros2-chess pytest src/chess_irb120/test/ -v
```

| Test Module | Scope & Coverage |
| :--- | :--- |
| [`test_aruco_detector.py`](src/chess_irb120/test/test_aruco_detector.py) | JSON `0..31` piece mapping, height lookup, synthetic 32/32 ArUco decoding, and FEN synthesis. |
| [`test_pipeline_aruco_image.py`](src/chess_irb120/test/test_pipeline_aruco_image.py) | End-to-end real-image validation (board segmentation + HSV occupancy + padded 4×4 ArUco + parallax + FEN). |
| [`test_smoke_pipeline.py`](src/chess_irb120/test/test_smoke_pipeline.py) | Locked homography, IP/Mock camera sources, ROS 2 node pub/sub cycle, and `web_bridge_node` REST actions. |
| [`test_stockfish_node.py`](src/chess_irb120/test/test_stockfish_node.py) | Stockfish UCI move generation, castling/en passant/promotion, 2-step capture DTO, FEN sanitization, and Windows TCP handshake. |
| [`test_table_calibrator.py`](src/chess_irb120/test/test_table_calibrator.py) | Direct 4-ArUco homography (`60..63`), `.env` trim offsets, piece height Z calculation, 580 mm reach check, and JSON cache. |
| [`test_synthetic_table_pipeline.py`](src/chess_irb120/test/test_synthetic_table_pipeline.py) | Synthetic slotted table + rotated chessboard projection, Stockfish move, and capture payload generation. |
| [`test_synthetic_multi_cases.py`](src/chess_irb120/test/test_synthetic_multi_cases.py) | Multi-angle battery (`0°`, `+20°`, `-25°` capture) plus Gaussian optical noise robustness ($\text{RMSE} < 0.25\text{ mm}$). |
| [`test_synthetic_flow_stages.py`](src/chess_irb120/test/test_synthetic_flow_stages.py) | Stage-by-stage visual generation and end-to-end metric verification for all 6 pipeline stages. |

### 9.2 Real-Image Vision Pipeline Validation (Expected vs. Obtained)

Measured on real high-resolution camera photographs in [`src/chess_irb120/test/img/`](src/chess_irb120/test/img) (outputs archived in [`src/chess_irb120/test/results/`](src/chess_irb120/test/results)):

| Dataset Image | Resolution | Expected Pieces | Obtained ArUcos | Obtained HSV Occupancy | Auto-Rotation / Parallax $\alpha$ | Obtained FEN | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| `test_aruco.jpg` | `1600×900` | `4` (2W, 2B) | **`4 / 4`** (100%) | `4` (2W, 2B) | `0°` / `0.0546` | `8/8/6P1/2q5/6P1/1k6/8/8 w - - 0 1` | **PASS** |
| `test_2.jpg` | `4032×3024` | `32` (16W, 16B) | **`32 / 32`** (100%) | `33` (16W, 17B)* | `180°` / `0.1112` | `rnbkqb1r/1ppppppp/p4n2/8/8/7N/PPPPPPPP/RNBKQB1R w - - 0 1` | **PASS** |
| `test_3.jpg` | `3024×4032` | `32` (16W, 16B) | **`32 / 32`** (100%) | `32` (16W, 16B) | `270°` / `0.0971` | `rnbkqbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBKQBNR w - - 0 1` | **PASS** |

<sub>*In `test_2.jpg`, one empty border square showed a shadow false positive in raw HSV occupancy (`33`), which was cleanly filtered out by the 4×4 ArUco verification stage yielding exact `32 / 32` piece accuracy.</sub>

### 9.3 Synthetic Multi-Angle & Capture Pipeline Validation (Expected vs. Obtained)

End-to-end validation across arbitrary board positions, yaw rotations, and capture scenarios on the synthetic slotted table (`test_synthetic_flow_stages.py` & `test_synthetic_multi_cases.py`):

| Scenario | Board Pose (Center, Yaw) | Expected Behavior | Obtained Calibration RMSE | Obtained Robot Base Coordinates `(X, Y, Z)` [mm] | Reach Check ($\le 580\text{ mm}$) | Verdict |
| :--- | :---: | :--- | :---: | :--- | :---: | :---: |
| **Case A** (`case_a_yaw_0`) | `(335, 0) mm`, `0.0°` | 1-step opening (`e7e5`, Black Pawn `h=133 mm`) | `9.81e-6 mm` | `e7 [353.70, 88.29, 254.28]` → `e5 [353.68, 16.28, 187.78]` | Within reach (`364.5 mm`) | **PASS** |
| **Case B** (`case_b_yaw_plus20`) | `(335, -45) mm`, `+20.0°` | 1-step advance (`d7d5`, Black Pawn `h=133 mm`) | `9.81e-6 mm` | `d7 [349.56, 44.02, 254.28]` → `d5 [324.96, -23.59, 187.78]` | Within reach (`352.3 mm`) | **PASS** |
| **Case C** (`case_c_yaw_minus25`) | `(335, +45) mm`, `-25.0°` | 2-step capture (`d5e4`):<br>1. `eliminate` White Pawn (`h=133 mm`)<br>2. `move` Black Knight (`h=143 mm`) | `9.81e-6 mm` | 1. `e4 [359.60, 34.57, 254.28]` → `discard [200.00, -250.00, 40.00]`<br>2. `d5 [311.83, 52.08, 259.28]` → `e4 [359.60, 34.57, 187.78]` | Within reach (`361.3 mm`) | **PASS** |
| **Optical Noise Stress** | Gaussian noise + blur | Reprojection error `< 0.25 mm` | `< 0.25 mm` | Stable 4-ArUco lock and valid target projection | Within reach | **PASS** |

### 9.4 Visual Validation Evidence

#### Real-Image 2×2 Vision Output (`test_2.jpg` — 32/32 Pieces Detected with 180° Auto-Orientation)

![Unified 2x2 ArUco Vision Dashboard on test_2.jpg](src/chess_irb120/test/results/test_2/aruco_dashboard.png)

#### 4-ArUco Table Calibration & Robot Base Projection (`test_synthetic_table_pipeline.py`)

![4-ArUco Calibration Flow and Projection to ABB IRB 120 Base Frame](src/chess_irb120/test/results/synthetic_table_pipeline_dashboard.png)

#### Multi-Case Validation Across Board Rotations (`0°`, `+20°`, and `-25°` Capture)

![Multi-Case Validation under Board Rotations (0°, +20°, and -25° with Capture)](src/chess_irb120/test/results/synthetic_multi_cases_comparison.png)

#### 6-Stage End-to-End Pipeline Summary (`case_c_yaw_minus25` — 2-Step Capture)

![6-Stage Pipeline Summary for 2-Step Capture at -25 Degrees](src/chess_irb120/test/results/synthetic_flow_stages/case_c_yaw_minus25/06_pipeline_flow_summary.png)
