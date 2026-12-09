import React from "react";
import { Composition, registerRoot } from "remotion";
import { calculateClipMetadata, ClipComp, ClipCompProps } from "./ClipComp";

const DEFAULT_PROPS: ClipCompProps = {
  videoSrc: "",
  duration: 10,
  fps: 30,
  hookTitle: "Why Most AI Clips Fail",
  hookHighlight: "AI Clips",
  payoffCallback: "1 Thread From First Frame",
  payoffAt: 7.5,
  accentKeywords: ["system", "thread"],
  words: [],
  subSegs: [{ src_s: 0, src_e: 10, clip_s: 0, clip_e: 10, punch: 1 }],
  framing: { layout: "full", src_ar: 16 / 9, face_track: [{ t: 0, cx: 0.5, cy: 0.4 }] },
  captionY: 1410,
  cardY: 420,
  overlays: [],
  zooms: [],
  style: {
    active_theme: "carbon_gold",
    motion_intensity: "standard",
    safe_zones: { top_px: 136, bottom_px: 340, left_px: 56, right_px: 136 },
    captions: { max_words_per_line: 3, uppercase: true, style: "frosted_pill", font_size_px: 58 },
    themes: {
      carbon_gold: {
        label: "Studio Carbon + Signal Gold",
        bg: "#0C0D10",
        surface: "rgba(18, 20, 26, 0.88)",
        surface_solid: "#14161D",
        surface_alt: "#1D202A",
        border: "rgba(255, 255, 255, 0.13)",
        accent_border: "rgba(250, 204, 21, 0.42)",
        text: "#FAFAFA",
        muted: "#A1A1AA",
        accent: "#FACC15",
        accent_secondary: "#FEF08A",
        accent_ink: "#0C0D10",
        caption_bg: "rgba(12, 13, 16, 0.90)",
      },
    },
  },
};

export const RemotionRoot: React.FC = () => (
  <Composition
    id="ClipComp"
    component={ClipComp}
    fps={30}
    width={1080}
    height={1920}
    durationInFrames={300}
    defaultProps={DEFAULT_PROPS}
    calculateMetadata={calculateClipMetadata}
  />
);

registerRoot(RemotionRoot);
