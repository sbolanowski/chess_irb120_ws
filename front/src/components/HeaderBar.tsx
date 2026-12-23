"use client";

import React from "react";
import {
  Wifi,
  WifiOff,
  ShieldCheck,
  AlertTriangle,
  LayoutGrid,
  Eye,
  Cpu,
} from "lucide-react";

export type WorkspaceLayout = "all" | "vision" | "engine";

interface HeaderBarProps {
  bridgeConnected: boolean;
  webcamIpUrl: string;
  cameraMode: string;
  visionMode: string;
  isCalibrated: boolean;
  rmseMm: number | null;
  gameStatus: {
    game_phase: string;
    robot_pending: boolean;
    turn_count: number;
    frame_count: number;
  } | null;
  currentMoveUci: string | null;
  layoutMode: WorkspaceLayout;
  onChangeLayout: (mode: WorkspaceLayout) => void;
}

export const HeaderBar: React.FC<HeaderBarProps> = ({
  bridgeConnected,
  webcamIpUrl,
  cameraMode,
  visionMode,
  isCalibrated,
  rmseMm,
  gameStatus,
  currentMoveUci,
  layoutMode,
  onChangeLayout,
}) => {
  const phase = gameStatus?.game_phase || "WAITING_START";
  const robotPending = Boolean(gameStatus?.robot_pending);
  const turns = gameStatus?.turn_count ?? 0;
  const frames = gameStatus?.frame_count ?? 0;

  let phaseLabel = "READY";
  let phaseClass = "bg-neon/10 text-neon border-neon/30";

  if (phase === "ROBOT_THINKING") {
    phaseLabel = "COMPUTING";
    phaseClass = "bg-cyberCyan/15 text-cyberCyan border-cyberCyan/45 animate-pulse";
  } else if (phase === "ROBOT_MOVING" || robotPending) {
    phaseLabel = "ROBOT ACTIVE";
    phaseClass = "bg-amberHud/18 text-amberHud border-amberHud/50 animate-pulse";
  } else if (phase === "HUMAN_TURN") {
    phaseLabel = "HUMAN TURN";
    phaseClass = "bg-neon/20 text-neon border-neon/60";
  } else if (phase === "STOPPED") {
    phaseLabel = "STOPPED";
    phaseClass = "bg-crimsonHud/18 text-crimsonHud border-crimsonHud/50";
  }

  return (
    <header className="shrink-0 w-full px-5 lg:px-7 pt-4 pb-1 z-30">
      <div className="w-full rounded-xl border border-neon/20 bg-surface/85 backdrop-blur-xl shadow-panel px-4 lg:px-5 py-2 flex flex-wrap items-center justify-between gap-3">
        {/* Left: Emblem + Brand + Phase Badge */}
        <div className="flex items-center gap-3 min-w-0">
          <div className="flex items-center gap-2.5">
            <span className="w-8 h-8 rounded-lg flex items-center justify-center border border-neon/45 bg-neon/12 text-neon font-black text-base">
              ♔
            </span>
            <span className="text-xs sm:text-sm font-bold tracking-[0.16em] text-neon whitespace-nowrap">
              ABB IRB 120
            </span>
          </div>

          <span
            className={`px-2.5 py-1 rounded-md text-[10px] font-bold tracking-[0.14em] border uppercase ${phaseClass}`}
          >
            {phaseLabel}
          </span>

          {currentMoveUci && (
            <span className="px-2.5 py-1 rounded-md text-[10px] font-bold bg-amberHud/15 text-amberHud border border-amberHud/40">
              {currentMoveUci}
            </span>
          )}

          <span className="hidden xl:inline text-[11px] text-neonMuted pl-1">
            T{turns} · F{frames}
          </span>
        </div>

        {/* Center: Segmented Layout Switcher */}
        <div className="flex items-center p-0.5 rounded-lg border border-neon/20 bg-black/50">
          {(
            [
              { id: "all", label: "OVERVIEW", icon: LayoutGrid },
              { id: "vision", label: "VISION", icon: Eye },
              { id: "engine", label: "ENGINE", icon: Cpu },
            ] as const
          ).map(({ id, label, icon: Icon }) => {
            const active = layoutMode === id;
            return (
              <button
                key={id}
                onClick={() => onChangeLayout(id)}
                className={`flex items-center gap-1.5 px-3 py-1 rounded-md text-[10px] font-bold tracking-[0.14em] transition-all ${
                  active
                    ? "bg-neon text-[#020605]"
                    : "text-neon/70 hover:text-neon"
                }`}
              >
                <Icon className="w-3 h-3" />
                <span>{label}</span>
              </button>
            );
          })}
        </div>

        {/* Right: Minimal Status Badges */}
        <div className="flex items-center gap-2 text-[11px]">
          <span
            className={`flex items-center gap-1.5 px-2.5 py-1 rounded-md border ${
              bridgeConnected
                ? "border-neon/30 bg-neon/10 text-neon"
                : "border-amberHud/40 bg-amberHud/10 text-amberHud"
            }`}
          >
            {bridgeConnected ? (
              <Wifi className="w-3 h-3" />
            ) : (
              <WifiOff className="w-3 h-3" />
            )}
            <span className="text-[10px] font-bold tracking-wider">
              {bridgeConnected ? "ROS 2" : "CONNECTING"}
            </span>
          </span>

          <span
            className="hidden sm:inline px-2.5 py-1 rounded-md border border-neon/15 bg-black/40 text-[10px] text-neonSoft/80 uppercase tracking-wider"
            title={`IP (.env): ${webcamIpUrl}`}
          >
            {visionMode} · {cameraMode}
          </span>

          <span
            className={`hidden md:flex items-center gap-1.5 px-2.5 py-1 rounded-md border text-[10px] font-bold ${
              isCalibrated
                ? "border-neon/25 bg-neon/8 text-neon/90"
                : "border-amberHud/35 bg-amberHud/10 text-amberHud"
            }`}
            title={
              isCalibrated
                ? `4-ArUco table calibrated (RMSE ${rmseMm?.toFixed(2) ?? "0.00"} mm)`
                : "Waiting for table ArUcos 60..63"
            }
          >
            {isCalibrated ? (
              <>
                <ShieldCheck className="w-3 h-3 text-neon" />
                <span>
                  {rmseMm !== null ? `${rmseMm.toFixed(2)}mm` : "CAL"}
                </span>
              </>
            ) : (
              <>
                <AlertTriangle className="w-3 h-3 text-amberHud" />
                <span>CAL</span>
              </>
            )}
          </span>
        </div>
      </div>
    </header>
  );
};
