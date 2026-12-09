import React from "react";
import { AbsoluteFill, interpolate, OffthreadVideo, spring, staticFile, useCurrentFrame, useVideoConfig } from "remotion";
import type { MotionIntensity } from "../motion";
import { FONTS, ThemeTokens, WordItem } from "../templates";

export type CamBounds = {
  from: number;
  to: number;
  /** Normalized 0..1 source box [x0, y0, x1, y1] enclosing the clean speaker region */
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  /** Optional normalized face vertical center for ideal headroom when box is taller than needed */
  cy?: number;
  /** Optional smooth interpolation duration (sec) when the source 16:9 video morphs between PiP positions */
  morphInSec?: number;
};

export type EditorialHeaderBeat = {
  from: number;
  to: number;
  tag: string;
  title: React.ReactNode;
  subtitle?: string;
};

export type CustomVisualProps = {
  t: number;
  frame: number;
  fps: number;
  duration: number;
  from?: number;
  to?: number;
  videoSrc?: string;
  screenSrc?: string;
  framing?: {
    src_ar?: number;
    face_track?: { t: number; cx: number; cy: number; zoom?: number }[];
    cam_track?: {
      t: number;
      cx: number;
      cy: number;
      w: number;
      fh?: number;
      pip_box?: { x0: number; y0: number; x1: number; y1: number; borderless?: boolean; exact?: boolean };
    }[];
  };
  accentKeywords?: string[];
  words: WordItem[];
  theme: ThemeTokens;
  intensity: MotionIntensity;
  data?: Record<string, unknown>;
};

export const clamp01 = (v: number) => Math.max(0, Math.min(1, v));

export const popAt = (frame: number, fps: number, startSec: number, stiffness = 190, damping = 20) => {
  if (frame < Math.round(startSec * fps) - 1) return 0;
  return spring({
    frame: Math.max(0, frame - Math.round(startSec * fps)),
    fps,
    config: { damping, stiffness, mass: 0.72 },
  });
};

const cleanTok = (w: string) => w.replace(/^[.,!?;:"'()]+|[.,!?;:"'()]+$/g, "").toLowerCase();

type CapChunk = { s: number; e: number; words: WordItem[] };

const buildEditorialCapChunks = (words: WordItem[]): CapChunk[] => {
  const chunks: CapChunk[] = [];
  let cur: CapChunk | null = null;
  for (let i = 0; i < words.length; i++) {
    const w = words[i];
    const prev = words[i - 1];
    const prevEnds = prev ? /[.!?]$/.test(prev.w) : false;
    const gap = prev ? w.s - prev.e : 0;
    const chars = cur ? cur.words.reduce((a, x) => a + x.w.length, 0) + w.w.length : 0;
    if (!cur || cur.words.length >= 3 || chars > 20 || prevEnds || gap > 0.32) {
      cur = { s: w.s, e: w.e, words: [] };
      chunks.push(cur);
    }
    cur.words.push(w);
    cur.e = w.e;
  }
  for (let i = 0; i < chunks.length; i++) {
    const nextS = chunks[i + 1]?.s ?? chunks[i].e + 0.35;
    chunks[i].e = Math.max(chunks[i].e, Math.min(nextS, chunks[i].e + 0.38));
  }
  return chunks;
};

/** Resolves the clean speaker box `[x0, y0, x1, y1]` at time `t` from explicit `camSchedule` or auto `framing` */
const resolveSpeakerBox = (
  t: number,
  camSchedule: CamBounds[] | undefined,
  framing: CustomVisualProps["framing"],
): { x0: number; y0: number; x1: number; y1: number; cy?: number } => {
  if (camSchedule && camSchedule.length > 0) {
    let idx = camSchedule.findIndex((c) => t >= c.from && t < c.to);
    if (idx < 0) idx = camSchedule.length - 1;
    const hit = camSchedule[idx];
    const mSec = hit.morphInSec ?? 0;
    if (idx > 0 && mSec > 0.01 && t - hit.from < mSec) {
      const prev = camSchedule[idx - 1];
      const u = clamp01((t - hit.from) / mSec);
      const ease = u * u * (3 - 2 * u);
      const pCy = prev.cy ?? (prev.y0 + prev.y1) * 0.5;
      const hCy = hit.cy ?? (hit.y0 + hit.y1) * 0.5;
      return {
        x0: prev.x0 + (hit.x0 - prev.x0) * ease,
        y0: prev.y0 + (hit.y0 - prev.y0) * ease,
        x1: prev.x1 + (hit.x1 - prev.x1) * ease,
        y1: prev.y1 + (hit.y1 - prev.y1) * ease,
        cy: pCy + (hCy - pCy) * ease,
      };
    }
    return hit;
  }
  const ct = framing?.cam_track ?? [];
  if (ct.length > 0) {
    let cur = ct[0];
    for (const item of ct) {
      if (item.t <= t + 0.02) cur = item;
    }
    const pb = cur.pip_box;
    if (pb) {
      const rw = pb.x1 - pb.x0;
      const rh = pb.y1 - pb.y0;
      const inX = pb.borderless || pb.exact ? 0 : rw * 0.045;
      const inY = pb.borderless || pb.exact ? 0 : rh * 0.045;
      return {
        x0: pb.x0 + inX,
        y0: pb.y0 + inY,
        x1: pb.x1 - inX,
        y1: pb.y1 - inY,
        cy: cur.cy,
      };
    }
  }
  const ft = framing?.face_track?.[0];
  const cx = ft?.cx ?? 0.5;
  const x0 = Math.max(0, Math.min(0.54, cx - 0.23));
  return { x0, y0: 0.02, x1: Math.min(1, x0 + 0.46), y1: 0.94, cy: ft?.cy ?? 0.36 };
};

/**
 * Crisp un-zoomed speaker card that fits `[x0..x1, y0..y1]` cleanly into `(cardW x cardH)`
 * with zero aspect distortion, zero macro face blow-up, and zero outer UI leak!
 */
export const TrackedSpeakerCard: React.FC<{
  videoSrc: string;
  srcAR?: number;
  cardW: number;
  cardH: number;
  box: { x0: number; y0: number; x1: number; y1: number; cy?: number };
  radius?: number;
}> = ({ videoSrc, srcAR = 16 / 9, cardW, cardH, box, radius = 36 }) => {
  const iw = Math.max(0.10, box.x1 - box.x0);
  const ih = Math.max(0.14, box.y1 - box.y0);
  const cardAR = cardW / Math.max(1, cardH);

  let cropW = iw;
  let cropH = (iw * srcAR) / cardAR;
  if (cropH > ih) {
    cropH = ih;
    cropW = (ih * cardAR) / srcAR;
  }

  const vx0 = (box.x0 + box.x1) * 0.5 - cropW * 0.5;
  let vy0 = box.y0;
  if (ih - cropH > 0.04 && box.cy !== undefined) {
    const idealTop = box.cy - cropH * 0.44;
    vy0 = Math.max(box.y0, Math.min(box.y1 - cropH, idealTop));
  }

  const vw = cardW / cropW;
  const vh = cardH / cropH;

  return (
    <div
      style={{
        width: cardW,
        height: cardH,
        borderRadius: radius,
        overflow: "hidden",
        position: "relative",
        border: "2px solid rgba(37, 99, 235, 0.20)",
        boxShadow: "0 24px 54px rgba(17, 18, 22, 0.14)",
        background: "#16181E",
      }}
    >
      <OffthreadVideo
        src={staticFile(videoSrc)}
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
};

/**
 * Option C — Light Editorial Paper Bento Shell (`1080x1920`)
 * - Warm Alabaster `#F4F3EE` studio canvas + subtle Cobalt `#2563EB` top progress bar
 * - Optional opening hero speaker card (`heroUntil` sec, `640x680`) smoothly morphing into the `396x420` top-right header card
 * - Animated editorial header on top-left (`tag`, `title`, `subtitle`)
 * - High-contrast `#111216` ink pill word-by-word captions (`52px`) on the `y = 540` seam
 * - Pure white `#FFFFFF` `1008x1244` Bento animation stage (`x = 36 .. 1044`, `y = 608 .. 1852`)
 */
export const EditorialBentoShell: React.FC<{
  videoSrc: string;
  words: WordItem[];
  accentKeywords?: string[];
  framing?: CustomVisualProps["framing"];
  camSchedule?: CamBounds[];
  headers: EditorialHeaderBeat[];
  heroUntil?: number;
  heroTag?: string;
  heroTitle?: React.ReactNode;
  children: React.ReactNode;
}> = ({
  videoSrc,
  words,
  accentKeywords = [],
  framing,
  camSchedule,
  headers,
  heroUntil = 0,
  heroTag = "KEY IDEA",
  heroTitle,
  children,
}) => {
  const frame = useCurrentFrame();
  const { fps, durationInFrames } = useVideoConfig();
  const t = frame / fps;

  const morphProgress =
    heroUntil > 0.1
      ? spring({
          frame: Math.max(0, frame - Math.round((heroUntil - 0.18) * fps)),
          fps,
          config: { damping: 22, stiffness: 165, mass: 0.85 },
        })
      : 1;

  // Interpolate speaker card from Centered Hero (`640x680` at `x=220, y=430`) -> Top-Right (`396x420` at `x=648, y=58`)
  const camLeft = interpolate(morphProgress, [0, 1], [220, 648]);
  const camTop = interpolate(morphProgress, [0, 1], [430, 58]);
  const camW = interpolate(morphProgress, [0, 1], [640, 396]);
  const camH = interpolate(morphProgress, [0, 1], [680, 420]);
  const camRad = interpolate(morphProgress, [0, 1], [46, 36]);
  const capY = interpolate(morphProgress, [0, 1], [1236, 540]);

  const activeHeader = headers.find((h) => t >= h.from && t < h.to) ?? headers[headers.length - 1];
  const headerPop = activeHeader ? popAt(frame, fps, activeHeader.from, 180, 21) : 1;

  const camBox = resolveSpeakerBox(t, camSchedule, framing);
  const chunks = React.useMemo(() => buildEditorialCapChunks(words), [words]);
  const curCap = chunks.find((c) => t >= c.s - 0.04 && t < c.e);
  const kwSet = React.useMemo(() => new Set(accentKeywords.map((k) => k.toLowerCase())), [accentKeywords]);
  const pct = Math.min(100, Math.max(0, (frame / Math.max(1, durationInFrames - 1)) * 100));

  return (
    <AbsoluteFill
      style={{
        background: "#F4F3EE",
        fontFamily: FONTS.display,
        color: "#111216",
        overflow: "hidden",
      }}
    >
      {/* Subtle Top Cobalt Progress Line */}
      <div style={{ position: "absolute", left: 0, right: 0, top: 0, height: 8, background: "rgba(17,18,22,0.08)", zIndex: 40 }}>
        <div style={{ width: `${pct}%`, height: "100%", background: "#2563EB" }} />
      </div>

      {/* Hero Opening Headline (only when `heroUntil > 0` before morph) */}
      {morphProgress < 0.98 && heroTitle ? (
        <div
          style={{
            position: "absolute",
            left: 52,
            right: 52,
            top: 132,
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            textAlign: "center",
            gap: 22,
            opacity: 1 - morphProgress,
            transform: `translateY(${-morphProgress * 28}px)`,
          }}
        >
          <span
            style={{
              fontFamily: FONTS.mono,
              fontSize: 28,
              fontWeight: 700,
              color: "#2563EB",
              background: "#EFF6FF",
              border: "2px solid #BFDBFE",
              padding: "10px 26px",
              borderRadius: 999,
              letterSpacing: "0.08em",
            }}
          >
            {heroTag}
          </span>
          <div
            style={{
              fontFamily: FONTS.heading,
              fontSize: 80,
              fontWeight: 700,
              lineHeight: 1.03,
              letterSpacing: "-0.035em",
              color: "#111216",
            }}
          >
            {heroTitle}
          </div>
        </div>
      ) : null}

      {/* Top-Left Editorial Header (`x = 36 .. 624, y = 58 .. 478`) */}
      {morphProgress > 0.02 && activeHeader ? (
        <div
          style={{
            position: "absolute",
            left: 40,
            width: 584,
            top: 58,
            height: 420,
            display: "flex",
            flexDirection: "column",
            justifyContent: "center",
            gap: 18,
            opacity: morphProgress * (0.25 + 0.75 * headerPop),
            transform: `translateY(${(1 - headerPop) * 14}px)`,
          }}
        >
          <span
            style={{
              alignSelf: "flex-start",
              fontFamily: FONTS.mono,
              fontSize: 25,
              fontWeight: 700,
              color: "#2563EB",
              background: "#EFF6FF",
              border: "2px solid #BFDBFE",
              padding: "8px 22px",
              borderRadius: 999,
              letterSpacing: "0.06em",
            }}
          >
            {activeHeader.tag}
          </span>
          <div
            style={{
              fontFamily: FONTS.heading,
              fontSize: 68,
              fontWeight: 700,
              lineHeight: 1.02,
              letterSpacing: "-0.035em",
              color: "#111216",
            }}
          >
            {activeHeader.title}
          </div>
          {activeHeader.subtitle ? (
            <div style={{ fontSize: 31, fontWeight: 600, color: "#52525B", lineHeight: 1.26 }}>
              {activeHeader.subtitle}
            </div>
          ) : null}
        </div>
      ) : null}

      {/* Morphing Un-Zoomed Speaker Camera Card */}
      <div style={{ position: "absolute", left: camLeft, top: camTop, zIndex: 20 }}>
        <TrackedSpeakerCard
          videoSrc={videoSrc}
          srcAR={framing?.src_ar ?? 16 / 9}
          cardW={Math.round(camW)}
          cardH={Math.round(camH)}
          box={camBox}
          radius={Math.round(camRad)}
        />
      </div>

      {/* High-Contrast Ink Word-by-Word Caption Pill on Seam */}
      {curCap ? (
        <div
          style={{
            position: "absolute",
            left: 36,
            right: 36,
            top: capY,
            transform: "translateY(-50%)",
            display: "flex",
            justifyContent: "center",
            zIndex: 30,
          }}
        >
          <div
            style={{
              padding: "16px 40px",
              borderRadius: 999,
              background: "#111216",
              boxShadow: "0 16px 36px rgba(17, 18, 22, 0.20)",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              flexWrap: "wrap",
              gap: "8px 20px",
            }}
          >
            {curCap.words.map((w, idx) => {
              const nextS = curCap.words[idx + 1]?.s ?? curCap.e;
              const isAct = t >= w.s - 0.03 && t < nextS;
              const isKw = kwSet.has(cleanTok(w.w));
              const txt = w.w.replace(/[.,;:]$/, "").toUpperCase();
              return (
                <span
                  key={idx}
                  style={{
                    fontFamily: FONTS.display,
                    fontSize: 52,
                    fontWeight: 800,
                    letterSpacing: "-0.015em",
                    color: isAct ? "#60A5FA" : isKw ? "#DBEAFE" : "#FFFFFF",
                    transform: isAct ? "scale(1.06)" : "scale(1)",
                    display: "inline-block",
                  }}
                >
                  {txt}
                </span>
              );
            })}
          </div>
        </div>
      ) : null}

      {/* White `#FFFFFF` Animated Bento Stage (`x = 36 .. 1044, y = 608 .. 1852` -> `1008x1244`!) */}
      {morphProgress > 0.02 ? (
        <div
          style={{
            position: "absolute",
            left: 36,
            right: 36,
            top: 608,
            bottom: 68,
            background: "#FFFFFF",
            borderRadius: 40,
            border: "2px solid rgba(17, 18, 22, 0.08)",
            boxShadow: "0 26px 64px rgba(17, 18, 22, 0.08)",
            padding: "38px 36px",
            overflow: "hidden",
            opacity: morphProgress,
            transform: `translateY(${(1 - morphProgress) * 64}px)`,
            display: "flex",
            flexDirection: "column",
          }}
        >
          {children}
        </div>
      ) : null}
    </AbsoluteFill>
  );
};

export const EditorialIcon: React.FC<{
  kind: "brain" | "desk" | "tool" | "book" | "search" | "db" | "doc" | "chat" | "code" | "bolt" | "check" | "clock" | "user";
  color?: string;
  size?: number;
}> = ({ kind, color = "#2563EB", size = 26 }) => {
  if (kind === "check") {
    return (
      <svg width={size} height={size} viewBox="0 0 24 24" fill="none">
        <path d="M5 12.5L9.5 17L19 7.5" stroke={color} strokeWidth="2.8" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
    );
  }
  if (kind === "brain") {
    return (
      <svg width={size} height={size} viewBox="0 0 24 24" fill="none">
        <rect x="6" y="6" width="12" height="12" rx="3" stroke={color} strokeWidth="2.1" />
        <rect x="9.5" y="9.5" width="5" height="5" rx="1" fill={color} />
        <path d="M9 3V6M15 3V6M9 18V21M15 18V21M3 9H6M3 15H6M18 9H21M18 15H21" stroke={color} strokeWidth="2" strokeLinecap="round" />
      </svg>
    );
  }
  if (kind === "desk") {
    return (
      <svg width={size} height={size} viewBox="0 0 24 24" fill="none">
        <path d="M12 3L3 8L12 13L21 8L12 3Z" stroke={color} strokeWidth="2.1" strokeLinejoin="round" />
        <path d="M3 12.5L12 17.5L21 12.5M3 17L12 22L21 17" stroke={color} strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
    );
  }
  if (kind === "tool" || kind === "code") {
    return (
      <svg width={size} height={size} viewBox="0 0 24 24" fill="none">
        <rect x="3" y="4" width="18" height="16" rx="3" stroke={color} strokeWidth="2.1" />
        <path d="M7.5 9.5L11 12.5L7.5 15.5M13 15.5H16.5" stroke={color} strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
    );
  }
  if (kind === "book") {
    return (
      <svg width={size} height={size} viewBox="0 0 24 24" fill="none">
        <path d="M5 4.5A2.5 2.5 0 0 1 7.5 2H19V18H7.5A2.5 2.5 0 0 0 5 20.5V4.5Z" stroke={color} strokeWidth="2.1" strokeLinejoin="round" />
        <path d="M5 19.5A2.5 2.5 0 0 1 7.5 17H19V22H7.5A2.5 2.5 0 0 1 5 19.5Z" stroke={color} strokeWidth="2.1" strokeLinejoin="round" />
        <path d="M9 7H15M9 11H13.5" stroke={color} strokeWidth="2.1" strokeLinecap="round" />
      </svg>
    );
  }
  if (kind === "search") {
    return (
      <svg width={size} height={size} viewBox="0 0 24 24" fill="none">
        <circle cx="11" cy="11" r="7" stroke={color} strokeWidth="2.2" />
        <path d="M20 20L16.3 16.3" stroke={color} strokeWidth="2.4" strokeLinecap="round" />
      </svg>
    );
  }
  if (kind === "db") {
    return (
      <svg width={size} height={size} viewBox="0 0 24 24" fill="none">
        <ellipse cx="12" cy="6" rx="8" ry="3" stroke={color} strokeWidth="2.1" />
        <path d="M4 6V12C4 13.66 7.58 15 12 15C16.42 15 20 13.66 20 12V6M4 12V18C4 19.66 7.58 21 12 21C16.42 21 20 19.66 20 18V12" stroke={color} strokeWidth="2.1" />
      </svg>
    );
  }
  if (kind === "chat") {
    return (
      <svg width={size} height={size} viewBox="0 0 24 24" fill="none">
        <path d="M21 12C21 16.4 16.97 20 12 20C10.4 20 8.9 19.6 7.6 18.9L3 20L4.3 16.1C3.5 14.9 3 13.5 3 12C3 7.6 7.03 4 12 4C16.97 4 21 7.6 21 12Z" stroke={color} strokeWidth="2.1" strokeLinejoin="round" />
      </svg>
    );
  }
  if (kind === "clock") {
    return (
      <svg width={size} height={size} viewBox="0 0 24 24" fill="none">
        <circle cx="12" cy="12" r="9" stroke={color} strokeWidth="2.1" />
        <path d="M12 7V12L15.5 14" stroke={color} strokeWidth="2.3" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
    );
  }
  if (kind === "user") {
    return (
      <svg width={size} height={size} viewBox="0 0 24 24" fill="none">
        <circle cx="12" cy="8" r="4" stroke={color} strokeWidth="2.1" />
        <path d="M4 20C4 16.69 7.58 14 12 14C16.42 14 20 16.69 20 20" stroke={color} strokeWidth="2.1" strokeLinecap="round" />
      </svg>
    );
  }
  if (kind === "bolt") {
    return (
      <svg width={size} height={size} viewBox="0 0 24 24" fill="none">
        <path d="M13 2L4.5 13.5H11.5L10.5 22L19.5 10.5H12.5L13 2Z" stroke={color} strokeWidth="2.1" strokeLinejoin="round" />
      </svg>
    );
  }
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none">
      <path d="M14 3H7C5.9 3 5 3.9 5 5V19C5 20.1 5.9 21 7 21H17C18.1 21 19 20.1 19 19V8L14 3Z" stroke={color} strokeWidth="2.1" strokeLinejoin="round" />
      <path d="M14 3V8H19M9 13H15M9 17H13" stroke={color} strokeWidth="2.1" strokeLinecap="round" />
    </svg>
  );
};

type NormRect = { x0: number; y0: number; x1: number; y1: number };

const CoverRegionVideo: React.FC<{
  videoSrc: string;
  srcAR: number;
  boxW: number;
  boxH: number;
  rect: NormRect;
  fitMode?: "cover" | "contain";
}> = ({ videoSrc, srcAR, boxW, boxH, rect, fitMode = "cover" }) => {
  const iw = Math.max(0.05, rect.x1 - rect.x0);
  const ih = Math.max(0.05, rect.y1 - rect.y0);
  const regAR = (iw * srcAR) / ih;
  const boxAR = boxW / Math.max(1, boxH);

  let cropW = iw;
  let cropH = ih;
  if (fitMode === "cover") {
    if (regAR > boxAR) {
      cropH = ih;
      cropW = (ih * boxAR) / srcAR;
    } else {
      cropW = iw;
      cropH = (iw * srcAR) / boxAR;
    }
  }
  const vx0 = (rect.x0 + rect.x1) * 0.5 - cropW * 0.5;
  const vy0 = (rect.y0 + rect.y1) * 0.5 - cropH * 0.5;
  const vw = boxW / cropW;
  const vh = boxH / cropH;

  return (
    <div style={{ position: "relative", width: boxW, height: boxH, overflow: "hidden" }}>
      <OffthreadVideo
        src={staticFile(videoSrc)}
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
};

/**
 * Built-in Studio-mode Multi-Cam Stream Visual (`"custom_visual": "dual_cam_stream"`).
 * Extracts two small side/corner webcams (`left_cam` & `right_cam`) into a crisp `1080x620` side-by-side
 * top reaction header and frames the un-duplicated center gameplay/content (`game_box`) large below!
 */
export const DualCamStreamVisual: React.FC<CustomVisualProps> = ({
  t,
  frame,
  videoSrc = "",
  framing,
  accentKeywords = [],
  words = [],
  data = {},
}) => {
  const { durationInFrames } = useVideoConfig();
  const srcAR = framing?.src_ar ?? 16 / 9;
  const rawLeft = (data.left_cam as NormRect | undefined) ?? { x0: 0.0, y0: 0.36, x1: 0.15, y1: 0.70 };
  const rawRight = (data.right_cam as NormRect | undefined) ?? { x0: 0.85, y0: 0.36, x1: 1.0, y1: 0.70 };
  const rawGame = (data.game_box as NormRect | undefined) ?? { x0: 0.15, y0: 0.0, x1: 0.85, y1: 1.0 };
  const topH = typeof data.top_h === "number" ? data.top_h : 620;

  const chunks = React.useMemo(() => buildEditorialCapChunks(words), [words]);
  const curCap = chunks.find((c) => t >= c.s - 0.04 && t < c.e);
  const kwSet = React.useMemo(() => new Set(accentKeywords.map((k) => k.toLowerCase())), [accentKeywords]);
  const pct = Math.min(100, Math.max(0, (frame / Math.max(1, durationInFrames - 1)) * 100));

  const gameIW = Math.max(0.15, rawGame.x1 - rawGame.x0);
  const gameIH = Math.max(0.15, rawGame.y1 - rawGame.y0);
  const gameAR = (gameIW * srcAR) / gameIH;
  const maxCardW = 1048;
  const maxCardH = Math.min(960, 1920 - topH - 290);
  let cardW = maxCardW;
  let cardH = Math.round(cardW / gameAR);
  if (cardH > maxCardH) {
    cardH = maxCardH;
    cardW = Math.round(cardH * gameAR);
  }
  const cardTop = topH + 74 + Math.max(0, Math.round((1920 - (topH + 74) - 210 - cardH) * 0.42));

  return (
    <AbsoluteFill style={{ background: "#090B10", fontFamily: FONTS.display, overflow: "hidden" }}>
      {/* Top Progress Line */}
      <div style={{ position: "absolute", left: 0, right: 0, top: 0, height: 6, background: "rgba(255,255,255,0.14)", zIndex: 45 }}>
        <div style={{ width: `${pct}%`, height: "100%", background: "#FACC15" }} />
      </div>

      {/* Top Side-by-Side Dual Reaction Webcams (`538px` + `4px` divider + `538px`) */}
      <div style={{ position: "absolute", left: 0, top: 0, width: 538, height: topH, overflow: "hidden", zIndex: 20 }}>
        <CoverRegionVideo videoSrc={videoSrc} srcAR={srcAR} boxW={538} boxH={topH} rect={rawLeft} />
      </div>
      <div style={{ position: "absolute", left: 538, top: 0, width: 4, height: topH, background: "rgba(255,255,255,0.22)", zIndex: 22 }} />
      <div style={{ position: "absolute", left: 542, top: 0, width: 538, height: topH, overflow: "hidden", zIndex: 20 }}>
        <CoverRegionVideo videoSrc={videoSrc} srcAR={srcAR} boxW={538} boxH={topH} rect={rawRight} />
      </div>
      <div style={{ position: "absolute", left: 0, right: 0, top: topH, height: 3, background: "rgba(255,255,255,0.20)", zIndex: 23 }} />

      {/* Lower Gameplay Stage with Soft Blurred Ambient Backdrop + Large Un-Duplicated Center Gameplay Card */}
      <div style={{ position: "absolute", left: 0, top: topH + 3, width: 1080, height: 1920 - topH - 3, overflow: "hidden", zIndex: 10 }}>
        <OffthreadVideo
          src={staticFile(videoSrc)}
          muted
          style={{
            width: "100%",
            height: "100%",
            objectFit: "cover",
            transform: "scale(1.24)",
            filter: "blur(42px) brightness(0.36) saturate(1.22)",
          }}
        />
      </div>

      <div
        style={{
          position: "absolute",
          left: Math.round((1080 - cardW) / 2),
          top: cardTop,
          width: cardW,
          height: cardH,
          borderRadius: 28,
          overflow: "hidden",
          border: "1.5px solid rgba(255, 255, 255, 0.20)",
          boxShadow: "0 28px 68px rgba(0, 0, 0, 0.68)",
          background: "#0B0D12",
          zIndex: 16,
        }}
      >
        <CoverRegionVideo videoSrc={videoSrc} srcAR={srcAR} boxW={cardW} boxH={cardH} rect={rawGame} fitMode="contain" />
      </div>

      {/* High-Contrast Seam Caption Pill */}
      {curCap ? (
        <div
          style={{
            position: "absolute",
            left: 36,
            right: 36,
            top: topH,
            transform: "translateY(-50%)",
            display: "flex",
            justifyContent: "center",
            zIndex: 35,
          }}
        >
          <div
            style={{
              padding: "15px 38px",
              borderRadius: 999,
              background: "rgba(11, 13, 18, 0.95)",
              border: "1.5px solid rgba(255, 255, 255, 0.16)",
              boxShadow: "0 18px 42px rgba(0, 0, 0, 0.58)",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              flexWrap: "wrap",
              gap: "8px 18px",
            }}
          >
            {curCap.words.map((w, idx) => {
              const nextS = curCap.words[idx + 1]?.s ?? curCap.e;
              const isAct = t >= w.s - 0.03 && t < nextS;
              const isKw = kwSet.has(cleanTok(w.w));
              const txt = w.w.replace(/[.,;:]$/, "").toUpperCase();
              return (
                <span
                  key={idx}
                  style={{
                    fontFamily: FONTS.display,
                    fontSize: 52,
                    fontWeight: 800,
                    letterSpacing: "-0.015em",
                    color: isAct ? "#FACC15" : isKw ? "#FEF08A" : "#FFFFFF",
                    transform: isAct ? "scale(1.06)" : "scale(1)",
                    display: "inline-block",
                  }}
                >
                  {txt}
                </span>
              );
            })}
          </div>
        </div>
      ) : null}
    </AbsoluteFill>
  );
};
