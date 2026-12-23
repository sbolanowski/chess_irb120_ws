"use client";

import React from "react";

interface TurnStatusBannerProps {
  gameStatus: {
    game_phase: string;
    turn_count: number;
    frame_count: number;
    last_event_message: string;
    last_update_ts: string;
  } | null;
  currentMoveUci: string | null;
}

export const TurnStatusBanner: React.FC<TurnStatusBannerProps> = ({
  gameStatus,
  currentMoveUci,
}) => {
  const phase = gameStatus?.game_phase || "WAITING_START";

  return (
    <div className="w-full px-3 py-1 border border-neon/30 bg-surface/90 flex items-center justify-between gap-2 text-[10px] text-neon">
      <div className="flex items-center gap-2 truncate">
        <span className="font-bold">[{phase}]</span>
        {currentMoveUci && (
          <span className="text-amberHud font-bold">UCI:{currentMoveUci}</span>
        )}
        <span className="text-neonMuted truncate">
          {gameStatus?.last_event_message || "Ready"}
        </span>
      </div>
      <span className="shrink-0 text-neonMuted">
        T:{gameStatus?.turn_count ?? 0} · F:{gameStatus?.frame_count ?? 0}
      </span>
    </div>
  );
};
