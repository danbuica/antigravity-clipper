import React from "react";
import { DualCamStreamVisual, type CustomVisualProps } from "./editorial_kit";

export type { CustomVisualProps } from "./editorial_kit";

/**
 * Registry for Studio-mode `9:16` React/Remotion visuals.
 * Includes built-in `"dual_cam_stream"` for multi-cam collab/reaction streams; add bespoke Editorial Bento
 * components here and reference them via `"custom_visual": "<key>"` in `clips_plan.json`.
 */
export const CUSTOM_VISUALS: Record<string, React.FC<CustomVisualProps>> = {
  dual_cam_stream: DualCamStreamVisual,
};
