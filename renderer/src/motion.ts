import { Easing, interpolate, spring } from "remotion";

export type MotionIntensity = "calm" | "standard" | "energetic";

export type MotionTokens = {
  damping: number;
  stiffness: number;
  mass: number;
  slidePx: number;
  scaleFrom: number;
  exitFrames: number;
  zoomExtra: number;
};

export const getMotionTokens = (intensity: MotionIntensity = "standard"): MotionTokens => {
  if (intensity === "calm") {
    return { damping: 24, stiffness: 155, mass: 0.85, slidePx: 18, scaleFrom: 0.96, exitFrames: 11, zoomExtra: 0.028 };
  }
  if (intensity === "energetic") {
    return { damping: 13, stiffness: 295, mass: 0.65, slidePx: 38, scaleFrom: 0.89, exitFrames: 7, zoomExtra: 0.055 };
  }
  return { damping: 18, stiffness: 220, mass: 0.75, slidePx: 26, scaleFrom: 0.93, exitFrames: 9, zoomExtra: 0.042 };
};

/**
 * Unified entry + exit envelope shared by EVERY graphic template so nothing feels pasted on:
 * - Enters upward (+slidePx -> 0) with spring settle
 * - Exits upward (0 -> -slidePx * 0.6) with smooth cubic fade
 */
export const useUnifiedPresence = (
  frame: number,
  fps: number,
  fromSec: number,
  toSec: number,
  intensity: MotionIntensity = "standard",
) => {
  const tok = getMotionTokens(intensity);
  const startF = Math.round(fromSec * fps);
  const endF = Math.round(toSec * fps);
  if (frame < startF || frame > endF) {
    return { visible: false, opacity: 0, translateY: tok.slidePx, scale: tok.scaleFrom, enter: 0 };
  }

  const enter = spring({
    frame: Math.max(0, frame - startF),
    fps,
    config: { damping: tok.damping, stiffness: tok.stiffness, mass: tok.mass },
  });

  const rem = endF - frame;
  const exit =
    rem >= tok.exitFrames
      ? 1
      : interpolate(rem, [0, tok.exitFrames], [0, 1], {
          easing: Easing.out(Easing.cubic),
          extrapolateLeft: "clamp",
          extrapolateRight: "clamp",
        });

  const opacity = Math.min(1, enter * 1.65) * exit;
  const translateY = (1 - enter) * tok.slidePx - (1 - exit) * (tok.slidePx * 0.55);
  const scale = (tok.scaleFrom + (1 - tok.scaleFrom) * enter) * (0.97 + 0.03 * exit);

  return { visible: true, opacity, translateY, scale, enter };
};

/**
 * Smooth ease-in / hold / ease-out emphasis zoom curve (never jumps).
 */
export const computeEmphasisZoom = (
  t: number,
  zooms: { from: number; to: number; scale?: number }[],
  intensity: MotionIntensity = "standard",
): number => {
  const tok = getMotionTokens(intensity);
  let add = 0;
  for (const z of zooms) {
    if (t < z.from || t > z.to) continue;
    const dur = Math.max(0.6, z.to - z.from);
    const ramp = Math.min(0.45, dur * 0.32);
    const up = interpolate(t, [z.from, z.from + ramp], [0, 1], {
      easing: Easing.inOut(Easing.cubic),
      extrapolateLeft: "clamp",
      extrapolateRight: "clamp",
    });
    const down = interpolate(t, [z.to - ramp, z.to], [1, 0], {
      easing: Easing.inOut(Easing.cubic),
      extrapolateLeft: "clamp",
      extrapolateRight: "clamp",
    });
    const targetAdd = z.scale ? Math.min(0.055, Math.max(0.025, z.scale - 1)) : tok.zoomExtra;
    add = Math.max(add, targetAdd * Math.min(up, down));
  }
  return 1 + add;
};
