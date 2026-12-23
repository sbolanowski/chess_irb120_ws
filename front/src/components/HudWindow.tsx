"use client";

import React from "react";
import { Maximize2, Minimize2 } from "lucide-react";

interface HudWindowProps {
  winId: string;
  title: string;
  badge?: React.ReactNode;
  actions?: React.ReactNode;
  isMaximized?: boolean;
  onToggleMaximize?: () => void;
  className?: string;
  bodyClassName?: string;
  accent?: "neon" | "amber" | "crimson";
  rounded?: "2xl" | "3xl";
  children: React.ReactNode;
}

export const HudWindow: React.FC<HudWindowProps> = ({
  winId,
  title,
  badge,
  actions,
  isMaximized = false,
  onToggleMaximize,
  className = "",
  bodyClassName = "",
  accent = "neon",
  rounded = "2xl",
  children,
}) => {
  const borderColor =
    accent === "amber"
      ? "border-amberHud/30"
      : accent === "crimson"
      ? "border-crimsonHud/30"
      : "border-neon/18";

  const dotColor =
    accent === "amber"
      ? "bg-amberHud"
      : accent === "crimson"
      ? "bg-crimsonHud"
      : "bg-neon";

  const radiusClass = "rounded-xl";

  const wrapperClasses = isMaximized
    ? `fixed inset-4 sm:inset-7 z-50 flex flex-col rounded-xl bg-[#05100D]/95 border ${borderColor} shadow-panel backdrop-blur-xl overflow-hidden`
    : `relative flex flex-col min-h-0 ${radiusClass} bg-gradient-to-b from-surfaceElevated/75 via-surface/85 to-[#040B09]/92 border ${borderColor} shadow-panel backdrop-blur-md overflow-hidden ${className}`;

  return (
    <>
      {isMaximized && (
        <div
          className="fixed inset-0 z-40 bg-black/75 backdrop-blur-md"
          onClick={onToggleMaximize}
        />
      )}

      <section className={wrapperClasses}>
        {/* Clean Header Strip */}
        <div className="shrink-0 px-4 pt-3.5 pb-2 flex items-center justify-between gap-3 select-none">
          <div className="flex items-center gap-2.5 min-w-0">
            <span className={`w-2 h-2 rounded-full shrink-0 ${dotColor}`} />
            <span className="text-[10px] font-semibold tracking-[0.2em] text-neonMuted">
              {winId}
            </span>
            <h2 className="text-xs font-bold tracking-[0.16em] uppercase text-neon truncate">
              {title}
            </h2>
            {badge && <div className="hidden sm:flex items-center ml-1">{badge}</div>}
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            {actions}
            {onToggleMaximize && (
              <button
                onClick={onToggleMaximize}
                className="w-7 h-7 rounded-md flex items-center justify-center text-neon/75 hover:text-[#020605] hover:bg-neon bg-neon/8 border border-neon/20 transition-all"
                title={isMaximized ? "Restore window (ESC)" : "Maximize window"}
                aria-label={isMaximized ? "Restore window" : "Maximize window"}
              >
                {isMaximized ? (
                  <Minimize2 className="w-3.5 h-3.5" />
                ) : (
                  <Maximize2 className="w-3.5 h-3.5" />
                )}
              </button>
            )}
          </div>
        </div>

        {/* Window Content Body */}
        <div className={`flex-1 min-h-0 flex flex-col ${bodyClassName}`}>
          {children}
        </div>
      </section>
    </>
  );
};
