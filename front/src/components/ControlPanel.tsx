"use client";

import React from "react";
import { Play, UserCheck, Bot, PowerOff, RotateCcw } from "lucide-react";

interface ControlPanelProps {
  gamePhase: string;
  robotPending: boolean;
  actionLoading: string | null;
  lastEventMessage?: string | null;
  lastUpdateTs?: string | null;
  onStartGame: () => void;
  onConfirmHumanMove: () => void;
  onConfirmRobotMove: () => void;
  onKillSystem: () => void;
  onRelaunchNodes: () => void;
  className?: string;
}

export const ControlPanel: React.FC<ControlPanelProps> = ({
  gamePhase,
  robotPending,
  actionLoading,
  lastEventMessage,
  lastUpdateTs,
  onStartGame,
  onConfirmHumanMove,
  onConfirmRobotMove,
  onKillSystem,
  onRelaunchNodes,
  className = "",
}) => {
  return (
    <div
      className={`rounded-xl border border-neon/20 bg-gradient-to-b from-surfaceElevated/80 to-surface/90 shadow-panel backdrop-blur-md px-4 py-3.5 flex flex-col gap-3 ${className}`}
    >
      {/* Tactical Action Dock */}
      <div className="flex flex-wrap items-center justify-center gap-2.5">
        {/* 1. START */}
        <button
          onClick={onStartGame}
          disabled={actionLoading !== null}
          className={`flex-1 min-w-[105px] flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg text-xs font-bold tracking-wider uppercase border transition-all disabled:opacity-40 ${
            gamePhase === "WAITING_START"
              ? "bg-neon text-[#020605] border-neon hover:brightness-110"
              : "bg-neon/12 text-neon border-neon/40 hover:bg-neon hover:text-[#020605]"
          }`}
          title="Start game / capture initial board ([SPACE] webcam_node)"
        >
          <Play className="w-3.5 h-3.5 fill-current shrink-0" />
          <span>START</span>
        </button>

        {/* 2. HUMAN DONE */}
        <button
          onClick={onConfirmHumanMove}
          disabled={actionLoading !== null}
          className={`flex-1 min-w-[110px] flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg text-xs font-bold tracking-wider uppercase border transition-all disabled:opacity-40 ${
            gamePhase === "HUMAN_TURN"
              ? "bg-cyberCyan text-[#020605] border-cyberCyan hover:brightness-110"
              : "bg-cyberCyan/10 text-cyberCyan border-cyberCyan/35 hover:bg-cyberCyan hover:text-[#020605]"
          }`}
          title="Confirm human move ([SPACE] player_node)"
        >
          <UserCheck className="w-3.5 h-3.5 shrink-0" />
          <span>HUMAN MOVE</span>
        </button>

        {/* 3. RELEASE ROBOT */}
        <button
          onClick={onConfirmRobotMove}
          disabled={actionLoading !== null}
          className={`flex-1 min-w-[125px] flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg text-xs font-bold tracking-wider uppercase border transition-all disabled:opacity-40 ${
            robotPending
              ? "bg-amberHud text-[#020605] border-amberHud animate-pulse"
              : "bg-amberHud/10 text-amberHud border-amberHud/35 hover:bg-amberHud hover:text-[#020605]"
          }`}
          title="Release robot node ([SPACE] irb120_node)"
        >
          <Bot className="w-3.5 h-3.5 shrink-0" />
          <span>RELEASE ROBOT</span>
        </button>

        {/* 4. RESTART (when STOPPED) or STOP */}
        {gamePhase === "STOPPED" ? (
          <button
            onClick={onRelaunchNodes}
            disabled={actionLoading !== null}
            className="flex-1 min-w-[115px] flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg text-xs font-bold tracking-wider uppercase bg-neon text-[#020605] border border-neon hover:brightness-110 transition-all disabled:opacity-40"
            title="Restart ROS 2 nodes"
          >
            <RotateCcw className="w-3.5 h-3.5 shrink-0" />
            <span>RESTART</span>
          </button>
        ) : (
          <button
            onClick={onKillSystem}
            disabled={actionLoading !== null}
            className="flex-1 min-w-[95px] flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg text-xs font-bold tracking-wider uppercase border border-crimsonHud/45 bg-crimsonHud/12 text-crimsonHud hover:bg-crimsonHud hover:text-[#020605] transition-all disabled:opacity-40"
            title="Stop active ROS 2 game nodes (--kill)"
          >
            <PowerOff className="w-3.5 h-3.5 shrink-0" />
            <span>STOP</span>
          </button>
        )}
      </div>

      {/* Clean single-line live console stream */}
      <div
        className="px-3.5 py-1.5 rounded-lg bg-black/55 border border-neon/12 text-[11px] text-neonSoft/80 truncate flex items-center gap-2"
        title={lastEventMessage || "System ready"}
      >
        <span className="w-1.5 h-1.5 rounded-full bg-neon shrink-0 animate-pulse" />
        {lastUpdateTs && (
          <span className="text-neonMuted shrink-0">
            {lastUpdateTs.slice(-8)}
          </span>
        )}
        <span className="truncate">
          {lastEventMessage || "System ready. Press START to begin."}
        </span>
      </div>
    </div>
  );
};
