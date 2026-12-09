import React from "react";
import type { CustomVisualProps } from "./editorial_kit";

export type { CustomVisualProps } from "./editorial_kit";

/**
 * Registry for bespoke Studio-mode (`9:16` Editorial Bento) React/Remotion visuals.
 * Reference any key added here via `"custom_visual": "<key>"` in `clips_plan.json`.
 */
export const CUSTOM_VISUALS: Record<string, React.FC<CustomVisualProps>> = {};
