#!/usr/bin/env bash
# ==============================================================================
# ROS 2 Jazzy Launcher - Chess with ABB IRB 120
# ==============================================================================
# Launches:
#   - Graphical window for `board_node` (Rectified View + 8x8 Occupancy Heatmap, headless terminal)
#   - 5 terminals for: webcam_node, aruco_node|pieces_node, stockfish_node, irb120_node, player_node
# ==============================================================================


unset GTK_PATH
unset GIO_MODULE_DIR
unset GTK_EXE_PREFIX
unset GTK_IM_MODULE_FILE
unset GSETTINGS_SCHEMA_DIR
unset GDK_BACKEND_VSCODE_SNAP_ORIG


set -euo pipefail

WS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_PY="${WS_DIR}/src/chess_irb120/chess_irb120/config.py"
ROS_SETUP="/opt/ros/jazzy/setup.bash"

if [[ -t 1 && -z "${NO_COLOR:-}" ]]; then
    C_RESET=$'\033[0m'
    C_BOLD=$'\033[1m'
    C_DIM=$'\033[2m'
    C_RED=$'\033[31m'
    C_GREEN=$'\033[32m'
    C_YELLOW=$'\033[33m'
    C_BLUE=$'\033[34m'
    C_CYAN=$'\033[36m'
else
    C_RESET=""
    C_BOLD=""
    C_DIM=""
    C_RED=""
    C_GREEN=""
    C_YELLOW=""
    C_BLUE=""
    C_CYAN=""
fi

log_info()   { echo "${C_BOLD}${C_BLUE}[INFO]${C_RESET} $*"; }
log_ok()     { echo "${C_BOLD}${C_GREEN}[OK]${C_RESET} $*"; }
log_warn()   { echo "${C_BOLD}${C_YELLOW}[WARN]${C_RESET} $*"; }
log_action() { echo "${C_BOLD}${C_YELLOW}[ACTION]${C_RESET} $*"; }
log_error()  { echo "${C_BOLD}${C_RED}[ERROR]${C_RESET} $*" >&2; }

DEFAULT_VISION="$(python3 -c "import runpy; cfg=runpy.run_path('${CONFIG_PY}'); print(cfg['DEFAULT_VISION_MODE'])" 2>/dev/null || echo "aruco")"
DEFAULT_CAMERA="$(python3 -c "import runpy; cfg=runpy.run_path('${CONFIG_PY}'); print(cfg['DEFAULT_CAMERA_MODE'])" 2>/dev/null || echo "mock")"

VISION_MODE="${DEFAULT_VISION}"
CAMERA_MODE="${DEFAULT_CAMERA}"
CUSTOM_IP=""
CUSTOM_VIDEO=""
USE_TABS=false
FORCE_BUILD=false
KILL_ONLY=false
KILL_NODES_ONLY=false
NO_FRONT=false

DEFAULT_IP_URL="$(python3 -c "import runpy; cfg=runpy.run_path('${CONFIG_PY}'); print(cfg.get('WEBCAM_IP_URL', 'http://172.27.184.222:8080/video'))" 2>/dev/null || echo "http://172.27.184.222:8080/video")"
BRIDGE_PORT="$(python3 -c "import runpy; cfg=runpy.run_path('${CONFIG_PY}'); print(cfg.get('WEB_BRIDGE_PORT', 8090))" 2>/dev/null || echo "8090")"
FRONT_PORT="$(python3 -c "import runpy; cfg=runpy.run_path('${CONFIG_PY}'); print(cfg.get('FRONTEND_PORT', 3000))" 2>/dev/null || echo "3000")"

print_usage() {
    cat <<EOF
Usage:
  ./launch_chess.sh [options]

Main options:
  -m, --mode <aruco|pieces>   Select the vision branch to launch:
                                - aruco  -> launch aruco_node (ArUco markers)
                                - pieces -> launch pieces_node (real pieces with CV)
                              (Default in config.py: ${DEFAULT_VISION})

  -c, --camera <ip|mock>      Select the capture mode in webcam_node:
                                - ip     -> network IP camera stream
                                - mock   -> local video simulating a webcam
                              (Default in config.py: ${DEFAULT_CAMERA})

  --ip <url>                  Override WEBCAM_IP_URL for this session (e.g. http://192.168.1.50:8080/video).
  --video <path>              Override MOCK_VIDEO_PATH for this session.
  -b, --build                 Run 'colcon build --symlink-install' before launching.
  -t, --tabs                  Open the 5 terminals as tabs in a single window.
  --no-front                  Do not launch/restart the Next.js frontend Docker container.
  -k, --kill                  Stop all active nodes and the dashboard Docker container.
  -h, --help                  Show this help message and exit.

Supported shortcuts:
  ./launch_chess.sh aruco
  ./launch_chess.sh pieces
  ./launch_chess.sh --mode aruco --camera mock
  ./launch_chess.sh --mode pieces --camera ip --ip http://192.168.1.100:8080/video
EOF
}

stop_running_nodes() {
    log_warn "Stopping active chess_irb120 game nodes..."
    pkill -f "chess_irb120/(webcam_node|board_node|table_calib_node|aruco_node|pieces_node|stockfish_node|irb120_node|player_node)" 2>/dev/null || true
}

stop_front_and_bridge() {
    log_warn "Stopping web_bridge_node and Docker container chess-irb120-front..."
    pkill -f "chess_irb120/web_bridge_node" 2>/dev/null || true
    if command -v docker >/dev/null 2>&1; then
        if [[ -f "${WS_DIR}/front/docker-compose.yml" ]]; then
            docker compose -f "${WS_DIR}/front/docker-compose.yml" down 2>/dev/null || true
        fi
        docker rm -f chess-irb120-front 2>/dev/null || true
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        aruco|pieces)
            VISION_MODE="$1"
            shift
            ;;
        -m|--mode)
            [[ $# -lt 2 ]] && { log_error "Missing value for $1 (aruco|pieces)"; exit 1; }
            VISION_MODE="$2"
            shift 2
            ;;
        -c|--camera)
            [[ $# -lt 2 ]] && { log_error "Missing value for $1 (ip|mock)"; exit 1; }
            CAMERA_MODE="$2"
            shift 2
            ;;
        --ip)
            [[ $# -lt 2 ]] && { log_error "Missing URL/IP after --ip"; exit 1; }
            CUSTOM_IP="$2"
            shift 2
            ;;
        --video)
            [[ $# -lt 2 ]] && { log_error "Missing video path after --video"; exit 1; }
            CUSTOM_VIDEO="$2"
            shift 2
            ;;
        -b|--build)
            FORCE_BUILD=true
            shift
            ;;
        -t|--tabs)
            USE_TABS=true
            shift
            ;;
        --no-front)
            NO_FRONT=true
            shift
            ;;
        --kill-nodes)
            KILL_NODES_ONLY=true
            shift
            ;;
        -k|--kill)
            KILL_ONLY=true
            shift
            ;;
        -h|--help)
            print_usage
            exit 0
            ;;
        *)
            log_error "Unknown parameter: $1"
            print_usage
            exit 1
            ;;
    esac
done

if [[ "${KILL_NODES_ONLY}" == true ]]; then
    stop_running_nodes
    log_ok "Game nodes stopped (--kill-nodes)."
    exit 0
fi

if [[ "${KILL_ONLY}" == true ]]; then
    stop_running_nodes
    stop_front_and_bridge
    log_ok "Nodes and Docker dashboard stopped."
    exit 0
fi

if [[ "${VISION_MODE}" != "aruco" && "${VISION_MODE}" != "pieces" ]]; then
    log_error "--mode must be 'aruco' or 'pieces' (received: '${VISION_MODE}')."
    exit 1
fi

if [[ "${CAMERA_MODE}" != "ip" && "${CAMERA_MODE}" != "mock" ]]; then
    log_error "--camera must be 'ip' or 'mock' (received: '${CAMERA_MODE}')."
    exit 1
fi

if [[ ! -f "${ROS_SETUP}" ]]; then
    log_error "ROS 2 Jazzy was not found at ${ROS_SETUP}."
    exit 1
fi

if [[ "${FORCE_BUILD}" == true || ! -f "${WS_DIR}/install/setup.bash" ]]; then
    log_info "Building workspace with colcon build --symlink-install..."
    (
        set +u
        source "${ROS_SETUP}"
        cd "${WS_DIR}"
        colcon build --symlink-install
    )
fi

# Close any leftover game node instances before relaunching
stop_running_nodes

if [[ "${VISION_MODE}" == "aruco" ]]; then
    VISION_EXEC="aruco_node"
    VISION_TITLE="[2/5] VISION - ARUCO"
    BOARD_GUI_ARG="-p enable_gui:=false"
else
    VISION_EXEC="pieces_node"
    VISION_TITLE="[2/5] VISION - CV PIECES"
    BOARD_GUI_ARG="-p enable_gui:=true"
fi

ENV_CMD="export RCUTILS_COLORIZED_OUTPUT=1 && export OPENCV_FFMPEG_LOGLEVEL=0 && export OPENCV_LOG_LEVEL=ERROR && source '${ROS_SETUP}' && source '${WS_DIR}/install/setup.bash'"

ACTIVE_IP_URL="${DEFAULT_IP_URL}"
if [[ -n "${CUSTOM_IP}" ]]; then
    ACTIVE_IP_URL="${CUSTOM_IP}"
fi

# Build parameters for webcam_node and web_bridge_node
WEBCAM_ARGS="-p camera_mode:=${CAMERA_MODE}"
BRIDGE_ARGS="-p port:=${BRIDGE_PORT} -p camera_mode:=${CAMERA_MODE} -p vision_mode:=${VISION_MODE} -p ip_url:='${ACTIVE_IP_URL}'"
if [[ -n "${CUSTOM_IP}" ]]; then
    WEBCAM_ARGS="${WEBCAM_ARGS} -p ip_url:='${CUSTOM_IP}'"
fi
if [[ -n "${CUSTOM_VIDEO}" ]]; then
    WEBCAM_ARGS="${WEBCAM_ARGS} -p video_path:='${CUSTOM_VIDEO}'"
fi

mkdir -p "${WS_DIR}/log"
BOARD_LOG="${WS_DIR}/log/board_node_gui.log"
BRIDGE_LOG="${WS_DIR}/log/web_bridge_node.log"

TERM_LAYOUT="separate windows"
if [[ "${USE_TABS}" == true ]]; then
    TERM_LAYOUT="tabs"
fi

echo "${C_DIM}========================================================================${C_RESET}"
echo "${C_BOLD}${C_CYAN}[LAUNCH]${C_RESET} ${C_BOLD}ROS 2 Jazzy Architecture - ABB IRB 120 Chess${C_RESET}"
echo "  ${C_DIM}- Workspace     :${C_RESET} ${WS_DIR}"
echo "  ${C_DIM}- Vision Mode   :${C_RESET} ${C_BOLD}${VISION_MODE}${C_RESET} (${VISION_EXEC})"
echo "  ${C_DIM}- Webcam Mode   :${C_RESET} ${C_BOLD}${CAMERA_MODE}${C_RESET} (IP .env: ${ACTIVE_IP_URL})"
if [[ "${VISION_MODE}" == "aruco" ]]; then
    echo "  ${C_DIM}- GUI Window    :${C_RESET} Unified 2x2 (Rectified View, 8x8 Occupancy, ID Matrix, and Digital Board)"
else
    echo "  ${C_DIM}- GUI Window    :${C_RESET} Board Node (Rectified View + 8x8 Occupancy Heatmap)"
fi
echo "  ${C_DIM}- ROS Bridge API:${C_RESET} ${C_BOLD}http://localhost:${BRIDGE_PORT}${C_RESET}"
echo "  ${C_DIM}- Web Dashboard :${C_RESET} ${C_BOLD}http://localhost:${FRONT_PORT}${C_RESET} (Next.js in Docker)"
echo "  ${C_DIM}- Terminals     :${C_RESET} 5 (${TERM_LAYOUT})"
echo "${C_DIM}========================================================================${C_RESET}"

# 1) Launch board_node, table_calib_node, and web_bridge_node in the background
bash -c "${ENV_CMD} && exec ros2 run chess_irb120 board_node --ros-args ${BOARD_GUI_ARG}" >"${BOARD_LOG}" 2>&1 &
bash -c "${ENV_CMD} && exec ros2 run chess_irb120 table_calib_node" >"${WS_DIR}/log/table_calib_node.log" 2>&1 &

if [[ "${NO_FRONT}" == false ]]; then
    pkill -f "chess_irb120/web_bridge_node" 2>/dev/null || true
    sleep 0.2
fi

if ! pgrep -f "chess_irb120/web_bridge_node" >/dev/null 2>&1; then
    bash -c "${ENV_CMD} && exec ros2 run chess_irb120 web_bridge_node --ros-args ${BRIDGE_ARGS}" >"${BRIDGE_LOG}" 2>&1 &
fi

# 2) Launch Next.js Dashboard in Docker (front/ folder)
if [[ "${NO_FRONT}" == false && -f "${WS_DIR}/front/docker-compose.yml" ]]; then
    if command -v docker >/dev/null 2>&1; then
        log_info "Launching Next.js Web Dashboard in Docker (http://localhost:${FRONT_PORT})..."
        (
            cd "${WS_DIR}/front"
            WEBCAM_IP_URL="${ACTIVE_IP_URL}" \
            FRONTEND_PORT="${FRONT_PORT}" \
            NEXT_PUBLIC_BRIDGE_URL="http://localhost:${BRIDGE_PORT}" \
            docker compose up -d --build
        ) || log_warn "Could not start the frontend Docker container."
    else
        log_warn "Docker is not available; skipping front container launch."
    fi
fi

# 3) Launch the 5 terminal nodes
declare -a TITLES=(
    "[1/5] WEBCAM (${CAMERA_MODE})"
    "${VISION_TITLE}"
    "[3/5] STOCKFISH"
    "[4/5] ROBOT IRB 120"
    "[5/5] PLAYER (Human)"
)

declare -a COMMANDS=(
    "${ENV_CMD} && ros2 run chess_irb120 webcam_node --ros-args ${WEBCAM_ARGS}"
    "${ENV_CMD} && ros2 run chess_irb120 ${VISION_EXEC}"
    "${ENV_CMD} && ros2 run chess_irb120 stockfish_node"
    "${ENV_CMD} && ros2 run chess_irb120 irb120_node"
    "${ENV_CMD} && ros2 run chess_irb120 player_node"
)

if [[ -n "${DISPLAY:-}" || -n "${WAYLAND_DISPLAY:-}" ]] && command -v gnome-terminal >/dev/null 2>&1; then
    if [[ "${USE_TABS}" == true ]]; then
        GT_ARGS=(--window)
        for i in "${!TITLES[@]}"; do
            if [[ $i -gt 0 ]]; then
                GT_ARGS+=(--tab)
            fi
            GT_ARGS+=(
                --title="${TITLES[$i]}"
                --working-directory="${WS_DIR}"
                -- bash -c "${COMMANDS[$i]}; echo ''; echo '[Process finished. Press Enter to close or run another command]'; exec bash"
            )
        done
        gnome-terminal "${GT_ARGS[@]}"
    else
        for i in "${!TITLES[@]}"; do
            gnome-terminal \
                --window \
                --title="${TITLES[$i]}" \
                --working-directory="${WS_DIR}" \
                -- bash -c "${COMMANDS[$i]}; echo ''; echo '[Process finished. Press Enter to close or run another command]'; exec bash"
            sleep 0.15
        done
    fi
elif [[ -n "${DISPLAY:-}" || -n "${WAYLAND_DISPLAY:-}" ]] && command -v x-terminal-emulator >/dev/null 2>&1; then
    for i in "${!TITLES[@]}"; do
        x-terminal-emulator -T "${TITLES[$i]}" -e bash -c "cd '${WS_DIR}' && ${COMMANDS[$i]}; exec bash" &
        sleep 0.15
    done
else
    log_info "No active graphical terminal environment: launching the 5 nodes in background (logs in ${WS_DIR}/log/)..."
    bash -c "${COMMANDS[0]}" >"${WS_DIR}/log/webcam_node.log" 2>&1 &
    bash -c "${COMMANDS[1]}" >"${WS_DIR}/log/${VISION_EXEC}.log" 2>&1 &
    bash -c "${COMMANDS[2]}" >"${WS_DIR}/log/stockfish_node.log" 2>&1 &
    bash -c "${COMMANDS[3]}" >"${WS_DIR}/log/irb120_node.log" 2>&1 &
    bash -c "${COMMANDS[4]}" >"${WS_DIR}/log/player_node.log" 2>&1 &
fi

log_ok "Launched: 5 ROS 2 nodes + 2x2 vision window + Docker Web Dashboard at http://localhost:${FRONT_PORT}"
log_action "Click 'Start Game' at http://localhost:${FRONT_PORT} (or press [SPACE] in '[1/5] WEBCAM') to begin."
log_info "To stop everything (ROS 2 nodes + Docker front): ./launch_chess.sh --kill"
