import React from "react";
import {
  AbsoluteFill,
  CalculateMetadataFunction,
  Easing,
  interpolate,
  OffthreadVideo,
  spring,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import { CUSTOM_VISUALS } from "./custom";
import { computeEmphasisZoom, MotionIntensity } from "./motion";
import { HookTitleBar, OverlayItem, OverlayRenderer, ProgressBar, ThemeTokens, WordCaptions, WordItem } from "./templates";

type SubSeg = {
  src_s: number;
  src_e: number;
  clip_s: number;
  clip_e: number;
  punch: number;
  is_cold_open?: boolean;
};

type ShotMode = "full" | "vertical_native" | "screen_speaker" | "screen_only" | "two_speaker" | "stage";
type ViewMode = ShotMode;

type PipBox = { x0: number; y0: number; x1: number; y1: number; exact?: boolean; borderless?: boolean };
type CamSpec = { cx: number; cy: number; w: number; fh?: number; pip_box?: PipBox };
type ContentBox = { x: number; y: number; w: number; h: number; light?: boolean; bleed?: boolean };

type ShotSpec = {
  start: number;
  end: number;
  mode: ShotMode;
  allow_stage?: boolean;
  face_cx?: number;
  face_cy?: number;
  face_zoom?: number;
  split_y?: number;
  speaker_pos?: "top" | "bottom";
  caption_y?: number;
  cam?: CamSpec;
  content_box?: ContentBox;
};

type FramingSpec = {
  layout: ShotMode;
  multitrack?: boolean;
  src_ar: number;
  screen_ar?: number;
  shots?: ShotSpec[];
  face_track?: { t: number; cx: number; cy: number; zoom?: number }[];
  cam_crop?: CamSpec;
  cam_track?: ({ t: number } & CamSpec)[];
  screen_stops?: { t: number; cx: number; cy: number; zoom: number }[];
  speaker_top?: { cx: number; cy: number; w: number };
  speaker_bottom?: { cx: number; cy: number; w: number };
};

export type ClipCompProps = {
  videoSrc: string;
  screenSrc?: string;
  duration: number;
  fps: number;
  hookTitle: string;
  hookHighlight?: string;
  payoffCallback?: string;
  payoffAt: number;
  customVisual?: string;
  customData?: Record<string, unknown>;
  accentKeywords: string[];
  words: WordItem[];
  subSegs: SubSeg[];
  framing: FramingSpec;
  captionY: number;
  captionYFull?: number;
  captionYSplit?: number;
  cardY: number;
  cardYFull?: number;
  cardYSplit?: number;
  overlays: OverlayItem[];
  zooms: { from: number; to: number; scale?: number }[];
  style: {
    active_theme: string;
    motion_intensity: MotionIntensity;
    show_progress_bar?: boolean;
    show_hook_bar?: boolean;
    safe_zones: { top_px: number; bottom_px: number; left_px: number; right_px: number };
    captions: Record<string, unknown>;
    themes: Record<string, ThemeTokens>;
  };
};

const W = 1080;
const H = 1920;
const STAGE_OVERLAY_TYPES = new Set([
  "before_after",
  "build_list",
  "number_counter",
  "callout_card",
  "cycle_loop",
  "architecture_grid",
  "parallel_flow",
  "step_pipeline",
]);

export const calculateClipMetadata: CalculateMetadataFunction<ClipCompProps> = async ({ props }) => {
  const fps = props.fps || 30;
  const durationInFrames = Math.max(15, Math.round((props.duration || 10) * fps));
  return { fps, width: W, height: H, durationInFrames, props };
};

const interpTrack = (track: { t: number; cx: number; cy: number; zoom?: number }[], t: number) => {
  if (!track || track.length === 0) return { cx: 0.5, cy: 0.38, zoom: 1.0 };
  if (track.length === 1 || t <= track[0].t) return { ...track[0], zoom: track[0].zoom ?? 1.0 };
  if (t >= track[track.length - 1].t) {
    const last = track[track.length - 1];
    return { ...last, zoom: last.zoom ?? 1.0 };
  }
  const i = track.findIndex((k, idx) => idx < track.length - 1 && t >= k.t && t <= track[idx + 1].t);
  const a = track[Math.max(0, i)];
  const b = track[Math.min(track.length - 1, i + 1)];
  if (b.t - a.t <= 0.04) {
    return t >= b.t ? { ...b, zoom: b.zoom ?? 1.0 } : { ...a, zoom: a.zoom ?? 1.0 };
  }
  const p = interpolate(t, [a.t, b.t], [0, 1], {
    easing: Easing.inOut(Easing.cubic),
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const za = a.zoom ?? 1.0;
  const zb = b.zoom ?? 1.0;
  return {
    cx: a.cx + (b.cx - a.cx) * p,
    cy: a.cy + (b.cy - a.cy) * p,
    zoom: za + (zb - za) * p,
  };
};

const interpCamTrack = (
  track: ({ t: number } & CamSpec)[] | undefined,
  fallback: CamSpec,
  t: number,
): CamSpec => {
  if (!track || track.length === 0) return fallback;
  if (track.length === 1 || t <= track[0].t) return track[0];
  if (t >= track[track.length - 1].t) return track[track.length - 1];
  const i = track.findIndex((k, idx) => idx < track.length - 1 && t >= k.t && t <= track[idx + 1].t);
  const a = track[Math.max(0, i)];
  const b = track[Math.min(track.length - 1, i + 1)];
  if (b.t - a.t <= 0.04) {
    return t >= b.t ? b : a;
  }
  const p = interpolate(t, [a.t, b.t], [0, 1], {
    easing: Easing.inOut(Easing.cubic),
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const pip =
    a.pip_box && b.pip_box
      ? {
          x0: a.pip_box.x0 + (b.pip_box.x0 - a.pip_box.x0) * p,
          y0: a.pip_box.y0 + (b.pip_box.y0 - a.pip_box.y0) * p,
          x1: a.pip_box.x1 + (b.pip_box.x1 - a.pip_box.x1) * p,
          y1: a.pip_box.y1 + (b.pip_box.y1 - a.pip_box.y1) * p,
        }
      : p >= 0.5
        ? b.pip_box
        : a.pip_box;
  return {
    cx: a.cx + (b.cx - a.cx) * p,
    cy: a.cy + (b.cy - a.cy) * p,
    w: a.w + (b.w - a.w) * p,
    fh: a.fh !== undefined && b.fh !== undefined ? a.fh + (b.fh - a.fh) * p : (b.fh ?? a.fh),
    pip_box: pip,
  };
};

const interpScreenStops = (stops: { t: number; cx: number; cy: number; zoom: number }[], t: number) => {
  if (!stops || stops.length === 0) return { cx: 0.5, cy: 0.5, zoom: 1.0 };
  if (stops.length === 1 || t <= stops[0].t) return stops[0];
  if (t >= stops[stops.length - 1].t) return stops[stops.length - 1];
  const i = stops.findIndex((k, idx) => idx < stops.length - 1 && t >= k.t && t <= stops[idx + 1].t);
  const a = stops[Math.max(0, i)];
  const b = stops[Math.min(stops.length - 1, i + 1)];
  const p = interpolate(t, [a.t, b.t], [0, 1], {
    easing: Easing.inOut(Easing.cubic),
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  return {
    cx: a.cx + (b.cx - a.cx) * p,
    cy: a.cy + (b.cy - a.cy) * p,
    zoom: a.zoom + (b.zoom - a.zoom) * p,
  };
};

const CoverVideoBox: React.FC<{
  src: string;
  boxW: number;
  boxH: number;
  srcAR: number;
  cx: number;
  cy: number;
  zoom: number;
  topAnchored?: boolean;
}> = ({ src, boxW, boxH, srcAR, cx, cy, zoom, topAnchored }) => {
  const boxAR = boxW / boxH;
  const baseW = srcAR >= boxAR ? boxH * srcAR : boxW;
  const baseH = baseW / srcAR;
  const vw = baseW * zoom;
  const vh = baseH * zoom;
  const left = Math.min(0, Math.max(boxW - vw, boxW / 2 - cx * vw));
  const maxTrimRatio = zoom > 1.5 ? 0.115 : 0.08;
  const top =
    topAnchored && cy < 0.56
      ? Math.min(0, Math.max(boxH - vh, Math.min(-0.05 * (vh - baseH), Math.max(-maxTrimRatio * vh, 0.44 * boxH - cy * vh))))
      : Math.min(0, Math.max(boxH - vh, boxH / 2 - cy * vh));

  return (
    <div style={{ position: "relative", width: boxW, height: boxH, overflow: "hidden" }}>
      <OffthreadVideo
        src={src}
        muted
        style={{ position: "absolute", left, top, width: vw, height: vh }}
      />
    </div>
  );
};

/** Builds a smooth view timeline that opens the Visual Stage (`"stage"`) ONLY on clean `"full"` shots */
const buildViewTimeline = (
  shots: ShotSpec[] | undefined,
  defaultMode: ShotMode,
  overlays: OverlayItem[],
  duration: number,
): { start: number; end: number; view: ViewMode }[] => {
  const baseShots: ShotSpec[] =
    shots && shots.length > 0 ? shots : [{ start: 0, end: duration + 1, mode: defaultMode, allow_stage: true }];

  const stageWins: { s: number; e: number }[] = [];
  for (const ov of overlays) {
    // Only open a half-screen Stage when explicitly requested (`placement: "stage"`), NEVER automatically!
    if (ov.placement !== "stage") continue;
    const s = Math.max(0.15, ov.from - 0.12);
    const e = Math.min(duration - 0.15, ov.to - 0.16);
    if (e - s < 0.8) continue;
    if (stageWins.length > 0 && s - stageWins[stageWins.length - 1].e <= 0.65) {
      stageWins[stageWins.length - 1].e = Math.max(stageWins[stageWins.length - 1].e, e);
    } else {
      stageWins.push({ s, e });
    }
  }

  const cuts = new Set<number>([0, duration + 1]);
  for (const sh of baseShots) {
    cuts.add(Math.max(0, sh.start));
    cuts.add(Math.max(0, sh.end));
  }
  for (const sw of stageWins) {
    cuts.add(sw.s);
    cuts.add(sw.e);
  }
  const pts = Array.from(cuts).sort((a, b) => a - b);
  const out: { start: number; end: number; view: ViewMode }[] = [];

  for (let i = 0; i < pts.length - 1; i++) {
    const a = pts[i];
    const b = pts[i + 1];
    if (b - a < 0.02) continue;
    const mid = (a + b) * 0.5;
    const sh = baseShots.find((x) => mid >= x.start && mid < x.end) ?? baseShots[baseShots.length - 1];
    let view: ViewMode = sh.mode;
    if (sh.mode === "full" && sh.allow_stage !== false) {
      const inStage = stageWins.some((sw) => mid >= sw.s && mid <= sw.e);
      if (inStage) view = "stage";
    }
    if (out.length > 0 && out[out.length - 1].view === view) {
      out[out.length - 1].end = b;
    } else {
      out.push({ start: a, end: b, view });
    }
  }
  return out.length > 0 ? out : [{ start: 0, end: duration + 1, view: defaultMode }];
};

const SPLIT_TOP_H = 880;
const STAGE_TOP_H = 950;

const rectForView = (
  view: ViewMode,
  _isMultitrack: boolean,
  fullCapY: number,
  splitY: number = SPLIT_TOP_H,
  speakerPos: "top" | "bottom" = "top",
) => {
  if (view === "stage") {
    return { x: 0, y: STAGE_TOP_H, w: W, h: H - STAGE_TOP_H, r: 0, glow: 0, scrOp: 0, stageOp: 1, camOp: 1, capY: STAGE_TOP_H, hookTop: 68 };
  }
  if (view === "screen_speaker") {
    const camY = speakerPos === "bottom" ? H - splitY : 0;
    const seamY = speakerPos === "bottom" ? H - splitY : splitY;
    return { x: 0, y: camY, w: W, h: splitY, r: 0, glow: 0, scrOp: 1, stageOp: 0, camOp: 1, capY: seamY, hookTop: 68 };
  }
  if (view === "screen_only") {
    return { x: 0, y: 0, w: W, h: splitY, r: 0, glow: 0, scrOp: 1, stageOp: 0, camOp: 0, capY: 1310, hookTop: 68 };
  }
  if (view === "two_speaker") {
    return { x: 0, y: 0, w: W, h: 960, r: 0, glow: 0, scrOp: 0, stageOp: 0, camOp: 1, capY: 960, hookTop: 68 };
  }
  return { x: 0, y: 0, w: W, h: H, r: 0, glow: 0, scrOp: 0, stageOp: 0, camOp: 1, capY: fullCapY, hookTop: 72 };
};

export const ClipComp: React.FC<ClipCompProps> = (p) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const t = frame / fps;

  const theme = p.style.themes[p.style.active_theme] ?? Object.values(p.style.themes)[0];
  const intensity = p.style.motion_intensity ?? "standard";
  const safe = p.style.safe_zones ?? { top_px: 92, bottom_px: 340, left_px: 56, right_px: 136 };

  const activeSeg = p.subSegs.find((s) => t >= s.clip_s && t < s.clip_e) ?? p.subSegs[p.subSegs.length - 1];
  const jumpPunch = activeSeg?.punch ?? 1.0;
  const emphasisZoom = computeEmphasisZoom(t, p.zooms ?? [], intensity);
  const totalSpeakerZoom = Math.min(1.065, Math.max(jumpPunch, emphasisZoom));

  const vUrl = staticFile(p.videoSrc);
  const screenUrl = p.screenSrc ? staticFile(p.screenSrc) : "";
  const isMultitrack = Boolean(p.framing.multitrack && screenUrl);
  const srcAR = p.framing.src_ar || 16 / 9;
  const screenAR = p.framing.screen_ar || 9 / 19.5;
  const fullCapY = p.captionYFull ?? p.captionY ?? 1510;

  const viewTimeline = React.useMemo(
    () => buildViewTimeline(p.framing.shots, p.framing.layout, p.overlays ?? [], p.duration),
    [p.framing.shots, p.framing.layout, p.overlays, p.duration],
  );

  const activeSegView = viewTimeline.find((v) => t >= v.start && t < v.end) ?? viewTimeline[viewTimeline.length - 1];
  const curView = activeSegView.view;

  const activeShot = p.framing.shots?.find((s) => t >= s.start && t < s.end) ?? p.framing.shots?.[p.framing.shots.length - 1];
  const curSplitY = activeShot?.split_y ?? SPLIT_TOP_H;
  const curSpeakerPos = activeShot?.speaker_pos ?? "top";

  // Smooth spring morphing on continuous raw shoots & `full <-> stage`; instant snap on pre-edited scene cuts!
  const baseR = rectForView(viewTimeline[0].view, isMultitrack, fullCapY, curSplitY, curSpeakerPos);
  let cx = baseR.x;
  let cy = baseR.y;
  let cw = baseR.w;
  let ch = baseR.h;
  let cr = baseR.r;
  let glow = baseR.glow;
  let scrOp = baseR.scrOp;
  let stageOp = baseR.stageOp;
  let camOp = baseR.camOp;
  let capY = baseR.capY;
  let hookTop = baseR.hookTop;

  for (let i = 1; i < viewTimeline.length; i++) {
    if (t >= viewTimeline[i].start) {
      const vPrev = viewTimeline[i - 1].view;
      const vNext = viewTimeline[i].view;
      const smoothMorph = isMultitrack || ((vPrev === "full" || vPrev === "stage") && (vNext === "full" || vNext === "stage"));
      const sp = smoothMorph
        ? spring({
            frame: Math.max(0, Math.round((t - viewTimeline[i].start) * fps)),
            fps,
            config: { damping: 21, stiffness: 175, mass: 0.8 },
          })
        : 1;
      const prev = rectForView(vPrev, isMultitrack, fullCapY, curSplitY, curSpeakerPos);
      const next = rectForView(vNext, isMultitrack, fullCapY, curSplitY, curSpeakerPos);
      cx += (next.x - prev.x) * sp;
      cy += (next.y - prev.y) * sp;
      cw += (next.w - prev.w) * sp;
      ch += (next.h - prev.h) * sp;
      cr += (next.r - prev.r) * sp;
      glow += (next.glow - prev.glow) * sp;
      scrOp += (next.scrOp - prev.scrOp) * sp;
      stageOp += (next.stageOp - prev.stageOp) * sp;
      camOp += (next.camOp - prev.camOp) * sp;
      capY += (next.capY - prev.capY) * sp;
      hookTop += (next.hookTop - prev.hookTop) * sp;
    }
  }
  if (activeShot?.caption_y !== undefined) {
    capY = activeShot.caption_y;
  }

  const hasFullCustom = Boolean(p.customVisual && CUSTOM_VISUALS[p.customVisual]);

  return (
    <AbsoluteFill style={{ background: theme.bg, overflow: "hidden" }}>
      {hasFullCustom && p.customVisual ? (
        (() => {
          const ClipCustom = CUSTOM_VISUALS[p.customVisual];
          return (
            <ClipCustom
              t={t}
              frame={frame}
              fps={fps}
              duration={p.duration}
              videoSrc={p.videoSrc}
              screenSrc={p.screenSrc}
              framing={p.framing}
              accentKeywords={p.accentKeywords ?? []}
              words={p.words ?? []}
              theme={theme}
              intensity={intensity}
              data={p.customData}
            />
          );
        })()
      ) : (
      <>
      {/* 0. Clean Ambient Studio Surface (plus soft blurred video backdrop on `screen_only` so wide games/demos have zero dead black void) */}
      {stageOp + scrOp > 0.01 ? (
        <AbsoluteFill
          style={{
            opacity: Math.min(1, stageOp + scrOp),
            background:
              stageOp > 0.02
                ? `radial-gradient(circle at 50% 26%, ${theme.accent}16 0%, ${theme.surface_alt} 38%, ${theme.bg} 82%)`
                : "#08090D",
          }}
        >
          {curView === "screen_only" ? (
            <OffthreadVideo
              src={isMultitrack ? screenUrl : vUrl}
              muted
              style={{
                width: "100%",
                height: "100%",
                objectFit: "cover",
                transform: "scale(1.18)",
                filter: "blur(42px) brightness(0.36) saturate(1.18)",
              }}
            />
          ) : null}
        </AbsoluteFill>
      ) : null}

      {/* 1A. Centered Screen Stage Layer (`screen_speaker` & `screen_only`) */}
      {scrOp > 0.01 ? (
        <div
          style={{
            position: "absolute",
            left: 0,
            top: curView === "screen_only" ? 160 : curSpeakerPos === "bottom" ? 0 : curSplitY,
            width: W,
            height: curView === "screen_only" ? 1240 : H - curSplitY,
            opacity: scrOp,
            overflow: "hidden",
            zIndex: 12,
          }}
        >
          {(() => {
            const isOnly = curView === "screen_only";
            const stageH = isOnly ? 1240 : H - curSplitY;
            const zoneTop = isOnly ? 20 : curSpeakerPos === "bottom" ? 38 : 54;
            const zoneBotPad = isOnly ? 20 : curSpeakerPos === "bottom" ? 54 : 38;
            const zoneH = stageH - zoneTop - zoneBotPad;

            if (isMultitrack) {
              const st = interpScreenStops(p.framing.screen_stops ?? [], t);
              const effZoom = Math.min(1.34, st.zoom * (emphasisZoom > 1.01 ? 1.03 : 1.0));
              if (screenAR < 0.85) {
                const cardH = Math.min(zoneH, 932);
                const basePhoneW = Math.round(cardH * screenAR);
                const cardW = Math.min(900, Math.round(basePhoneW * Math.min(1.32, 1 + (effZoom - 1) * 0.85)));
                const vidW = basePhoneW * effZoom;
                const vidH = cardH * effZoom;
                const vLeft = Math.min(0, Math.max(cardW - vidW, cardW / 2 - st.cx * vidW));
                const vTop = Math.min(0, Math.max(cardH - vidH, cardH / 2 - st.cy * vidH));
                return (
                  <div
                    style={{
                      position: "absolute",
                      left: Math.round((W - cardW) / 2),
                      top: zoneTop + Math.round((zoneH - cardH) / 2),
                      width: cardW,
                      height: cardH,
                      borderRadius: 36,
                      overflow: "hidden",
                      border: `1.5px solid ${theme.border}`,
                      boxShadow: "0 24px 60px rgba(0, 0, 0, 0.62)",
                      background: "#000",
                    }}
                  >
                    <OffthreadVideo
                      src={screenUrl}
                      muted
                      style={{ position: "absolute", left: vLeft, top: vTop, width: vidW, height: vidH }}
                    />
                  </div>
                );
              }
              const winW = 1032;
              const winH = Math.min(zoneH, Math.round(winW / Math.max(1.15, screenAR)));
              return (
                <div
                  style={{
                    position: "absolute",
                    left: Math.round((W - winW) / 2),
                    top: zoneTop + Math.round((zoneH - winH) / 2),
                    width: winW,
                    height: winH,
                    borderRadius: 24,
                    overflow: "hidden",
                    border: `1.5px solid ${theme.border}`,
                    boxShadow: "0 24px 60px rgba(0, 0, 0, 0.58)",
                    background: "#000",
                  }}
                >
                  <CoverVideoBox
                    src={screenUrl}
                    boxW={winW}
                    boxH={winH}
                    srcAR={screenAR}
                    cx={st.cx}
                    cy={st.cy}
                    zoom={effZoom}
                  />
                </div>
              );
            }

            // Single-stream: support full-bleed edge-to-edge (`cb.bleed`) OR centered fit (`x=540`, centered vertically)!
            const cb = activeShot?.content_box ?? { x: 0, y: 0, w: 1, h: 1, light: false, bleed: false };
            if (cb.bleed) {
              const boxW = W;
              const boxH = stageH;
              const boxAR = boxW / Math.max(1, boxH);
              const rawW = Math.max(0.12, cb.w);
              const rawH = Math.max(0.12, cb.h);
              let cropW = rawW;
              let cropH = (rawW * srcAR) / boxAR;
              if (cropH < rawH) {
                // Expand width slightly (staying >=0) or fit height so 100% of [cb.x..cb.x+cb.w] stays unclipped while filling edge-to-edge!
                cropH = rawH;
                cropW = (rawH * boxAR) / srcAR;
              }
              const cxMid = Math.max(cropW * 0.5, Math.min(1 - cropW * 0.5, cb.x + rawW * 0.5));
              const cyMid = Math.max(cropH * 0.5, Math.min(1 - cropH * 0.5, cb.y + rawH * 0.5));
              const vx0 = cxMid - cropW * 0.5;
              const vy0 = cyMid - cropH * 0.5;
              const vw = boxW / cropW;
              const vh = boxH / cropH;
              return (
                <div style={{ position: "absolute", inset: 0, overflow: "hidden" }}>
                  <OffthreadVideo
                    src={vUrl}
                    muted
                    style={{ position: "absolute", left: -vx0 * vw, top: -vy0 * vh, width: vw, height: vh }}
                  />
                </div>
              );
            }
            const isLight = Boolean(cb.light);
            const maxW = isOnly ? 1048 : isLight ? 1024 : 1064;
            const maxH = isOnly ? Math.min(zoneH, 940) : isLight ? Math.min(zoneH, 908) : Math.min(zoneH, 944);
            const regAR = (Math.max(0.22, cb.w) * srcAR) / Math.max(0.22, cb.h);
            let winW = maxW;
            let winH = Math.round(maxW / regAR);
            if (winH > maxH) {
              winH = maxH;
              winW = Math.round(maxH * regAR);
            }
            const vidW = winW / Math.max(0.1, cb.w);
            const vidH = winH / Math.max(0.1, cb.h);
            const vLeft = -cb.x * vidW;
            const vTop = -cb.y * vidH;

            return (
              <div
                style={{
                  position: "absolute",
                  left: Math.round((W - winW) / 2),
                  top: zoneTop + Math.round((zoneH - winH) / 2),
                  width: winW,
                  height: winH,
                  borderRadius: isOnly ? 26 : isLight ? 24 : 18,
                  overflow: "hidden",
                  border: isOnly || isLight ? "1.5px solid rgba(255,255,255,0.18)" : "none",
                  boxShadow: isOnly || isLight ? "0 28px 68px rgba(0, 0, 0, 0.65)" : "none",
                  background: isOnly ? "#0B0C10" : isLight ? "#FFFFFF" : "transparent",
                }}
              >
                <OffthreadVideo
                  src={vUrl}
                  muted
                  style={{ position: "absolute", left: vLeft, top: vTop, width: vidW, height: vidH }}
                />
              </div>
            );
          })()}
        </div>
      ) : null}

      {/* 1B. Two-Speaker Bottom Panel */}
      {curView === "two_speaker" ? (
        <div style={{ position: "absolute", left: 0, top: 960, width: W, height: 960, overflow: "hidden", zIndex: 12 }}>
          <CoverVideoBox
            src={vUrl}
            boxW={W}
            boxH={960}
            srcAR={srcAR}
            cx={p.framing.speaker_bottom?.cx ?? 0.72}
            cy={p.framing.speaker_bottom?.cy ?? 0.42}
            zoom={1.08 * emphasisZoom}
          />
        </div>
      ) : null}

      {/* 1C. Smoothly Spring-Morphing Speaker Camera Card (hidden cleanly on `screen_only` B-roll shots) */}
      {camOp > 0.01 ? (
      <div
        style={{
          position: "absolute",
          left: cx,
          top: cy,
          width: cw,
          height: ch,
          opacity: camOp,
          zIndex: 20,
        }}
      >
        {glow > 0.02 ? (
          <>
            <div
              style={{
                position: "absolute",
                inset: -18,
                borderRadius: cr + 18,
                background: `linear-gradient(140deg, rgba(255,255,255,0.45) 0%, ${theme.accent}66 52%, rgba(0,0,0,0) 100%)`,
                filter: "blur(24px)",
                opacity: 0.65 * glow,
                pointerEvents: "none",
              }}
            />
            <div
              style={{
                position: "absolute",
                inset: -3,
                borderRadius: cr + 3,
                background: `linear-gradient(140deg, rgba(255,255,255,0.85) 0%, ${theme.accent} 55%, rgba(255,255,255,0.18) 100%)`,
                boxShadow: "0 24px 58px rgba(0, 0, 0, 0.55)",
                opacity: glow,
                pointerEvents: "none",
              }}
            />
          </>
        ) : null}

        <div
          style={{
            position: "absolute",
            inset: 0,
            borderRadius: cr,
            overflow: "hidden",
            background: "#0B0C10",
          }}
        >
          {curView === "screen_speaker" && !isMultitrack ? (
            (() => {
              const cc = activeShot?.cam ?? interpCamTrack(
                p.framing.cam_track,
                p.framing.cam_crop ?? { cx: 0.82, cy: 0.78, w: 0.22 },
                t,
              );
              const pip = cc.pip_box;
              if (pip && pip.x1 - pip.x0 >= 0.10 && pip.y1 - pip.y0 >= 0.14) {
                const rawW = pip.x1 - pip.x0;
                const rawH = pip.y1 - pip.y0;
                const inRatioX = pip.exact || pip.borderless ? 0.0 : 0.045;
                const inRatioY = pip.exact || pip.borderless ? 0.0 : 0.042;
                const ix0 = pip.x0 + rawW * inRatioX;
                const ix1 = pip.x1 - rawW * inRatioX;
                const iy0 = pip.y0 + rawH * inRatioY;
                const iy1 = pip.y1 - rawH * inRatioY;
                const iw = Math.max(0.08, ix1 - ix0);
                const ih = Math.max(0.12, iy1 - iy0);
                const boxAR = cw / Math.max(1, ch);
                let cropW = iw;
                let cropH = (iw * srcAR) / boxAR;
                if (cropH > ih) {
                  cropH = ih;
                  cropW = (ih * boxAR) / srcAR;
                }
                const punch = pip.exact ? 1.0 : Math.min(1.03, Math.max(1.0, totalSpeakerZoom));
                cropW /= punch;
                cropH /= punch;
                const vx0 = (ix0 + ix1) * 0.5 - cropW * 0.5;
                let vy0: number;
                if (pip.exact) {
                  vy0 = iy0;
                } else if (pip.borderless) {
                  vy0 = Math.max(iy0, Math.min(iy1 - cropH, 0.025));
                } else {
                  const fhEst = cc.fh ?? Math.min(0.26, rawH * 0.4);
                  const idealVy0 = cc.cy - 1.05 * fhEst;
                  vy0 = Math.max(iy0, Math.min(iy1 - cropH, idealVy0));
                }
                const vw = cw / cropW;
                const vh = ch / cropH;
                return (
                  <div style={{ position: "relative", width: cw, height: ch, overflow: "hidden" }}>
                    <OffthreadVideo
                      src={vUrl}
                      muted
                      style={{
                        position: "absolute",
                        left: -vx0 * vw,
                        top: -vy0 * vh,
                        width: vw,
                        height: vh,
                      }}
                    />
                  </div>
                );
              }
              const baseFit = (cw / (Math.max(1, ch) * srcAR)) / Math.max(0.15, cc.w);
              const maxZoomByHead = cc.fh ? 1.0 / Math.max(0.3, cc.fh * 2.15) : 2.8;
              const zoomFromCrop = Math.min(maxZoomByHead, Math.max(1.0, baseFit)) * totalSpeakerZoom;
              return (
                <CoverVideoBox
                  src={vUrl}
                  boxW={cw}
                  boxH={ch}
                  srcAR={srcAR}
                  cx={cc.cx}
                  cy={Math.max(0.15, cc.cy - (cc.fh ?? 0.18) * 0.18)}
                  zoom={zoomFromCrop}
                />
              );
            })()
          ) : curView === "two_speaker" ? (
            <CoverVideoBox
              src={vUrl}
              boxW={cw}
              boxH={ch}
              srcAR={srcAR}
              cx={p.framing.speaker_top?.cx ?? 0.28}
              cy={p.framing.speaker_top?.cy ?? 0.42}
              zoom={1.08 * totalSpeakerZoom}
            />
          ) : (
            (() => {
              const ft = interpTrack(p.framing.face_track ?? [], t);
              const baseCx = activeShot?.face_cx ?? ft.cx;
              const baseCy = activeShot?.face_cy ?? ft.cy;
              const baseZoom = (activeShot?.face_zoom ?? ft.zoom ?? 1.0) * totalSpeakerZoom;
              let effCx = baseCx;
              let effZoom = baseZoom;
              if (!isMultitrack && Math.abs(baseCx - 0.5) >= 0.1 && activeShot?.face_zoom === undefined) {
                const boxAR = cw / Math.max(1, ch);
                const boxBaseW = srcAR >= boxAR ? ch * srcAR : cw;
                // Hard 1.30x max auto-zoom guardrail so a 1080p speaker face is NEVER blown up into a 2x macro head!
                const minSideZoom = Math.min(1.30, Math.max(1.0, cw / Math.max(1, boxBaseW) / 0.315));
                effZoom = Math.max(baseZoom, minSideZoom);
                const halfVis = Math.min(0.5, cw / Math.max(1, boxBaseW * effZoom) / 2);
                effCx = baseCx > 0.5 ? Math.max(baseCx, 0.53 + halfVis) : Math.min(baseCx, 0.47 - halfVis);
              }
              return (
                <CoverVideoBox
                  src={vUrl}
                  boxW={cw}
                  boxH={ch}
                  srcAR={srcAR}
                  cx={effCx}
                  cy={baseCy}
                  zoom={effZoom}
                  topAnchored
                />
              );
            })()
          )}
        </div>
        {/* Clean subtle horizontal divider line on Split & Stage seams */}
        {(scrOp > 0.05 && camOp > 0.05) || stageOp > 0.05 ? (
          <div
            style={{
              position: "absolute",
              left: 0,
              right: 0,
              top: stageOp > 0.05 || curSpeakerPos === "bottom" ? 0 : ch - 1,
              height: 2,
              background: "rgba(255,255,255,0.11)",
              pointerEvents: "none",
              zIndex: 25,
            }}
          />
        ) : null}
      </div>
      ) : null}

      {/* Subtle Readability Gradients on Full-Screen Camera */}
      {1 - Math.max(scrOp, stageOp) > 0.05 ? (
        <>
          <div
            style={{
              position: "absolute",
              left: 0,
              right: 0,
              top: 0,
              height: 300,
              opacity: 1 - Math.max(scrOp, stageOp),
              background: "linear-gradient(180deg, rgba(0,0,0,0.48) 0%, rgba(0,0,0,0) 100%)",
              pointerEvents: "none",
              zIndex: 24,
            }}
          />
          <div
            style={{
              position: "absolute",
              left: 0,
              right: 0,
              bottom: 0,
              height: 500,
              opacity: 1 - Math.max(scrOp, stageOp),
              background: "linear-gradient(0deg, rgba(0,0,0,0.62) 0%, rgba(0,0,0,0) 100%)",
              pointerEvents: "none",
              zIndex: 24,
            }}
          />
        </>
      ) : null}

      {/* 2. Thin Progress Bar */}
      {p.style.show_progress_bar !== false ? <ProgressBar payoffAt={p.payoffAt} theme={theme} /> : null}

      {/* 3. Persistent Hook Title Bar + Payoff Callback */}
      {p.style.show_hook_bar !== false ? (
        <HookTitleBar
          hookTitle={p.hookTitle}
          hookHighlight={p.hookHighlight}
          payoffCallback={p.payoffCallback}
          payoffAt={p.payoffAt}
          topPx={Math.round(hookTop)}
          leftPx={safe.left_px}
          rightPx={safe.right_px}
          theme={theme}
          intensity={intensity}
        />
      ) : null}

      {/* 4. Overlays (float cleanly over video by default; never auto-hijack into an empty Stage unless `placement: "stage"`) */}
      {(p.overlays ?? []).map((ov, idx) => {
        const ovMid = (ov.from + ov.to) * 0.5;
        const shotObj = p.framing.shots?.find((s) => ovMid >= s.start && ovMid < s.end);
        const shotMode = shotObj?.mode ?? p.framing.layout;
        let mode: "stage" | "hud" | "inline" = "inline";
        if (ov.placement === "stage" || shotMode === "stage") {
          mode = "stage";
        } else if (ov.placement === "hud" || shotMode === "screen_speaker" || shotMode === "screen_only") {
          mode = "hud";
        }
        const defaultY = mode === "hud" ? 1786 : p.cardYFull ?? p.cardY ?? 1160;
        const ySlot = ov.y ?? defaultY;
        return (
          <OverlayRenderer
            key={idx}
            item={ov}
            mode={mode}
            cardY={ySlot}
            leftPx={safe.left_px}
            rightPx={safe.right_px}
            words={p.words}
            theme={theme}
            intensity={intensity}
          />
        );
      })}

      {/* 5. Word-by-Word Captions */}
      <WordCaptions
        words={p.words ?? []}
        accentKeywords={p.accentKeywords ?? []}
        y={Math.round(capY)}
        leftPx={safe.left_px}
        rightPx={safe.right_px}
        captionCfg={p.style.captions as never}
        theme={theme}
        intensity={intensity}
      />
      </>
      )}
    </AbsoluteFill>
  );
};
