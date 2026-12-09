import React from "react";
import { loadFont as loadJakarta } from "@remotion/google-fonts/PlusJakartaSans";
import { loadFont as loadSpace } from "@remotion/google-fonts/SpaceGrotesk";
import { loadFont as loadMono } from "@remotion/google-fonts/JetBrainsMono";
import { Easing, interpolate, spring, useCurrentFrame, useVideoConfig } from "remotion";
import { CUSTOM_VISUALS } from "./custom";
import { getMotionTokens, MotionIntensity, useUnifiedPresence } from "./motion";

const { fontFamily: JAKARTA } = loadJakarta("normal", {
  weights: ["600", "700", "800"],
  subsets: ["latin"],
});
const { fontFamily: SPACE } = loadSpace("normal", {
  weights: ["700"],
  subsets: ["latin"],
});
const { fontFamily: MONO } = loadMono("normal", {
  weights: ["600", "700"],
  subsets: ["latin"],
});

export const FONTS = {
  display: JAKARTA,
  heading: SPACE,
  mono: MONO,
};

export type ThemeTokens = {
  label: string;
  bg: string;
  surface: string;
  surface_solid: string;
  surface_alt: string;
  border: string;
  accent_border: string;
  text: string;
  muted: string;
  accent: string;
  accent_secondary: string;
  accent_ink: string;
  caption_bg: string;
};

export type WordItem = { w: string; s: number; e: number; cold_open?: boolean };

export type OverlayItem = {
  type:
    | "keyword_pop"
    | "number_counter"
    | "build_list"
    | "before_after"
    | "callout_card"
    | "stat_badge"
    | "cycle_loop"
    | "architecture_grid"
    | "parallel_flow"
    | "step_pipeline"
    | "custom"
    | (string & {});
  from: number;
  to: number;
  placement?: "floating" | "stage" | "hud";
  y?: number;
  verdict?: boolean;
  component?: string;
  data?: Record<string, unknown>;
  text?: string;
  subtext?: string;
  from_val?: number;
  to_val?: number;
  prefix?: string;
  suffix?: string;
  label?: string;
  center_label?: string;
  source_label?: string;
  target_label?: string;
  items?: string[];
  before_label?: string;
  before_val?: string;
  after_label?: string;
  after_val?: string;
};

const splitLabelSub = (raw: string): { title: string; sub: string } => {
  const parts = raw.split(/\s*(?:·|—|:|->|→|\|)\s*/);
  if (parts.length >= 2) {
    return { title: parts[0].trim(), sub: parts.slice(1).join(" · ").trim() };
  }
  return { title: raw.trim(), sub: "" };
};

const LoopIcon: React.FC<{ color: string; size?: number; deg?: number }> = ({ color, size = 28, deg = 0 }) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 24 24"
    fill="none"
    style={{ transform: `rotate(${deg}deg)` }}
  >
    <path
      d="M20 11A8 8 0 0 0 6.3 6.3L4 8.5M4 4.5V8.5H8M4 13A8 8 0 0 0 17.7 17.7L20 15.5M20 19.5V15.5H16"
      stroke={color}
      strokeWidth="2.4"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
  </svg>
);

const PartGlyph: React.FC<{ index: number; color: string; size?: number }> = ({ index, color, size = 28 }) => {
  const k = index % 4;
  if (k === 0) {
    return (
      <svg width={size} height={size} viewBox="0 0 24 24" fill="none">
        <rect x="6" y="6" width="12" height="12" rx="3" stroke={color} strokeWidth="2.2" />
        <rect x="9.5" y="9.5" width="5" height="5" rx="1" fill={color} />
        <path d="M9 3V6M15 3V6M9 18V21M15 18V21M3 9H6M3 15H6M18 9H21M18 15H21" stroke={color} strokeWidth="2" strokeLinecap="round" />
      </svg>
    );
  }
  if (k === 1) {
    return (
      <svg width={size} height={size} viewBox="0 0 24 24" fill="none">
        <path d="M12 3L3 8L12 13L21 8L12 3Z" stroke={color} strokeWidth="2.2" strokeLinejoin="round" />
        <path d="M3 12.5L12 17.5L21 12.5" stroke={color} strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
        <path d="M3 17L12 22L21 17" stroke={color} strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
    );
  }
  if (k === 2) {
    return (
      <svg width={size} height={size} viewBox="0 0 24 24" fill="none">
        <rect x="3" y="4" width="18" height="16" rx="3" stroke={color} strokeWidth="2.2" />
        <path d="M7.5 9.5L11 12.5L7.5 15.5M13 15.5H16.5" stroke={color} strokeWidth="2.3" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
    );
  }
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none">
      <path d="M5 4.5A2.5 2.5 0 0 1 7.5 2H19V18H7.5A2.5 2.5 0 0 0 5 20.5V4.5Z" stroke={color} strokeWidth="2.2" strokeLinejoin="round" />
      <path d="M5 19.5A2.5 2.5 0 0 1 7.5 17H19V22H7.5A2.5 2.5 0 0 1 5 19.5Z" stroke={color} strokeWidth="2.2" strokeLinejoin="round" />
      <path d="M9 7H15M9 11H13.5" stroke={color} strokeWidth="2.2" strokeLinecap="round" />
    </svg>
  );
};

const cleanWord = (w: string) => w.replace(/^[.,!?;:"']+|[.,!?;:"']+$/g, "").toLowerCase();

/** Crisp inline vector icons so graphics look like studio motion design, never plain text boxes */
const SparkIcon: React.FC<{ color: string; size?: number }> = ({ color, size = 26 }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill="none">
    <path
      d="M13 2L4.5 13.5H11.5L10.5 22L19.5 10.5H12.5L13 2Z"
      fill={color}
      stroke={color}
      strokeWidth="1.5"
      strokeLinejoin="round"
    />
  </svg>
);

const CheckIcon: React.FC<{ color: string; size?: number }> = ({ color, size = 24 }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill="none">
    <path d="M5 12.5L9.5 17L19 7.5" stroke={color} strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" />
  </svg>
);

const CrossIcon: React.FC<{ color: string; size?: number }> = ({ color, size = 22 }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill="none">
    <path d="M6 6L18 18M18 6L6 18" stroke={color} strokeWidth="2.8" strokeLinecap="round" />
  </svg>
);

/**
 * 1. Persistent Hook Title Bar + Payoff Callback
 */
export const HookTitleBar: React.FC<{
  hookTitle: string;
  hookHighlight?: string;
  payoffCallback?: string;
  payoffAt: number;
  topPx: number;
  leftPx: number;
  rightPx: number;
  theme: ThemeTokens;
  intensity: MotionIntensity;
}> = ({
  hookTitle,
  hookHighlight,
  payoffCallback,
  payoffAt,
  topPx,
  leftPx,
  rightPx,
  theme,
  intensity,
}) => {
  const frame = useCurrentFrame();
  const { fps, durationInFrames } = useVideoConfig();
  if (!hookTitle) return null;

  const t = frame / fps;
  const clipDur = durationInFrames / fps;
  const tok = getMotionTokens(intensity);
  const hookEnd = Math.min(3.4, Math.max(2.2, payoffAt - 1.0));
  const hasPayoff = Boolean(payoffCallback) && payoffAt < clipDur - 0.3;
  const inHookWindow = t <= hookEnd + 0.15;
  const isPayoff = hasPayoff && t >= payoffAt - 0.05;
  if (!inHookWindow && !isPayoff) return null;

  const presHook = useUnifiedPresence(frame, fps, 0.04, hookEnd, intensity);
  const presPayoff = useUnifiedPresence(frame, fps, payoffAt, clipDur + 1, intensity);
  const pres = isPayoff ? presPayoff : presHook;
  const payoffPop = isPayoff
    ? spring({
        frame: Math.max(0, Math.round((t - payoffAt) * fps)),
        fps,
        config: { damping: tok.damping, stiffness: tok.stiffness },
      })
    : 0;
  const symPad = Math.max(48, Math.min(leftPx, rightPx));

  const hlLower = (hookHighlight || "").toLowerCase().trim();
  const renderHighlighted = (str: string) => {
    if (!hlLower) return str;
    const idx = str.toLowerCase().indexOf(hlLower);
    if (idx < 0) return str;
    return (
      <>
        {str.slice(0, idx)}
        <span style={{ color: theme.accent }}>{str.slice(idx, idx + hlLower.length)}</span>
        {str.slice(idx + hlLower.length)}
      </>
    );
  };

  return (
    <div
      style={{
        position: "absolute",
        top: topPx,
        left: symPad,
        right: symPad,
        display: "flex",
        justifyContent: "center",
        opacity: pres.opacity,
        transform: `translateY(${pres.translateY}px) scale(${pres.scale * (1 + 0.035 * Math.sin(payoffPop * Math.PI))})`,
        zIndex: 42,
        pointerEvents: "none",
      }}
    >
      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: 14,
          padding: "13px 26px",
          borderRadius: 999,
          background: isPayoff ? theme.accent : theme.surface_solid,
          border: `1.5px solid ${isPayoff ? theme.accent : theme.accent_border}`,
          boxShadow: isPayoff
            ? `0 18px 44px rgba(0,0,0,0.48), 0 0 28px ${theme.accent}55`
            : "0 14px 34px rgba(0, 0, 0, 0.48), inset 0 1px 0 rgba(255,255,255,0.14)",
          maxWidth: 960,
        }}
      >
        <span
          style={{
            width: 11,
            height: 11,
            borderRadius: 999,
            background: isPayoff ? theme.accent_ink : theme.accent,
            boxShadow: isPayoff ? "none" : `0 0 10px ${theme.accent}`,
            flexShrink: 0,
          }}
        />
        <span
          style={{
            fontFamily: FONTS.heading,
            fontWeight: 700,
            fontSize: 33,
            letterSpacing: "-0.02em",
            lineHeight: 1.15,
            color: isPayoff ? theme.accent_ink : theme.text,
            textAlign: "center",
          }}
        >
          {isPayoff ? payoffCallback : renderHighlighted(hookTitle)}
        </span>
      </div>
    </div>
  );
};

/**
 * 2. Word-by-Word Captions
 */
type CapChunk = { s: number; e: number; words: WordItem[] };

const buildCapChunks = (words: WordItem[], maxPerLine: number): CapChunk[] => {
  const chunks: CapChunk[] = [];
  let cur: CapChunk | null = null;
  for (let i = 0; i < words.length; i++) {
    const w = words[i];
    const prev = words[i - 1];
    const prevEndsSentence = prev ? /[.!?]$/.test(prev.w) : false;
    const gap = prev ? w.s - prev.e : 0;
    const charLen = cur ? cur.words.reduce((a, x) => a + x.w.length, 0) + w.w.length : 0;
    if (!cur || cur.words.length >= maxPerLine || charLen > 22 || prevEndsSentence || gap > 0.32) {
      cur = { s: w.s, e: w.e, words: [] };
      chunks.push(cur);
    }
    cur.words.push(w);
    cur.e = w.e;
  }
  for (let i = 0; i < chunks.length; i++) {
    const nextS = chunks[i + 1]?.s ?? chunks[i].e + 0.35;
    chunks[i].e = Math.max(chunks[i].e, Math.min(nextS, chunks[i].e + 0.40));
  }
  return chunks;
};

export const WordCaptions: React.FC<{
  words: WordItem[];
  accentKeywords: string[];
  y: number;
  leftPx: number;
  rightPx: number;
  captionCfg: {
    max_words_per_line?: number;
    uppercase?: boolean;
    style?: "frosted_pill" | "bold_stroke" | "minimal_clean";
    font_size_px?: number;
  };
  theme: ThemeTokens;
  intensity: MotionIntensity;
}> = ({ words, accentKeywords, y, leftPx, rightPx, captionCfg, theme, intensity }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const t = frame / fps;
  const tok = getMotionTokens(intensity);

  const chunks = React.useMemo(
    () => buildCapChunks(words, captionCfg.max_words_per_line ?? 3),
    [words, captionCfg.max_words_per_line],
  );
  const c = chunks.find((k) => t >= k.s - 0.04 && t < k.e);
  if (!c) return null;

  const pop = spring({
    frame: Math.max(0, frame - Math.round(c.s * fps)),
    fps,
    config: { damping: tok.damping, stiffness: tok.stiffness + 30, mass: 0.55 },
  });

  const kwSet = new Set(accentKeywords.map((k) => k.toLowerCase()));
  const totalChars = c.words.reduce((a, w) => a + w.w.length, 0);
  const baseSize = captionCfg.font_size_px ?? 56;
  const fontSize = totalChars > 20 ? baseSize - 10 : totalChars > 15 ? baseSize - 5 : baseSize;
  const capStyle = captionCfg.style ?? "frosted_pill";
  const upper = captionCfg.uppercase ?? true;
  const symPad = Math.max(48, Math.min(leftPx, rightPx));

  return (
    <div
      style={{
        position: "absolute",
        left: symPad,
        right: symPad,
        top: y,
        display: "flex",
        justifyContent: "center",
        transform: `translateY(-50%) translateY(${(1 - pop) * 12}px) scale(${0.93 + 0.07 * pop})`,
        zIndex: 40,
        pointerEvents: "none",
      }}
    >
      <div
        style={
          capStyle === "frosted_pill"
            ? {
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                flexWrap: "wrap",
                gap: "10px 22px",
                padding: "15px 30px",
                borderRadius: 24,
                background: theme.caption_bg,
                border: `1.5px solid ${theme.border}`,
                boxShadow: "0 18px 42px rgba(0,0,0,0.52), inset 0 1px 0 rgba(255,255,255,0.12)",
              }
            : {
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                flexWrap: "wrap",
                gap: "8px 20px",
                padding: "8px 16px",
              }
        }
      >
        {c.words.map((w, idx) => {
          const nextStart = c.words[idx + 1]?.s ?? c.e;
          const isActive = t >= w.s - 0.03 && t < nextStart;
          const isKw = kwSet.has(cleanWord(w.w));
          const rawTxt = w.w.replace(/[.,;:]$/, "");
          const displayTxt = upper ? rawTxt.toUpperCase() : rawTxt;
          const activeCapColor = theme.accent.toUpperCase() === "#2563EB" ? "#60A5FA" : theme.accent;
          const color = isActive ? activeCapColor : isKw ? theme.accent_secondary : "#FFFFFF";

          return (
            <span
              key={idx}
              style={{
                fontFamily: FONTS.display,
                fontWeight: 800,
                fontSize,
                letterSpacing: "-0.02em",
                lineHeight: 1.06,
                color,
                transform: isActive ? "scale(1.05)" : "scale(1)",
                WebkitTextStroke: capStyle === "bold_stroke" ? "9px #09090B" : undefined,
                paintOrder: capStyle === "bold_stroke" ? "stroke fill" : undefined,
                textShadow:
                  capStyle !== "frosted_pill" ? "0 6px 20px rgba(0, 0, 0, 0.75)" : undefined,
                whiteSpace: "nowrap",
              }}
            >
              {displayTxt}
            </span>
          );
        })}
      </div>
    </div>
  );
};

/**
 * 3. Thin Progress Bar
 */
export const ProgressBar: React.FC<{
  payoffAt: number;
  theme: ThemeTokens;
}> = ({ payoffAt, theme }) => {
  const frame = useCurrentFrame();
  const { durationInFrames, fps } = useVideoConfig();
  const pct = Math.min(100, Math.max(0, (frame / Math.max(1, durationInFrames - 1)) * 100));
  const payoffPct = Math.min(98, Math.max(5, ((payoffAt * fps) / Math.max(1, durationInFrames)) * 100));

  return (
    <div
      style={{
        position: "absolute",
        left: 0,
        right: 0,
        top: 0,
        height: 8,
        background: "rgba(255,255,255,0.12)",
        zIndex: 48,
      }}
    >
      <div
        style={{
          width: `${pct}%`,
          height: "100%",
          background: theme.accent,
          boxShadow: `0 0 14px ${theme.accent}`,
        }}
      />
      <div
        style={{
          position: "absolute",
          left: `${payoffPct}%`,
          top: 0,
          width: 4,
          height: 11,
          borderRadius: 2,
          background: "#FFFFFF",
          opacity: 0.75,
        }}
      />
    </div>
  );
};

/**
 * 4-9. Studio Motion Templates
 * Supports TWO presentation modes:
 * - `"stage"`: Full-size dimensional Bento scenes inside the dedicated `996x740` Visual Stage (when camera morphs down!)
 * - `"hud"`: Sleek, compact bottom-bar HUD badges during live screen recordings so the screen UI stays 100% uncovered!
 */
export const OverlayRenderer: React.FC<{
  item: OverlayItem;
  mode: "stage" | "hud" | "inline";
  cardY: number;
  leftPx: number;
  rightPx: number;
  words?: WordItem[];
  theme: ThemeTokens;
  intensity: MotionIntensity;
}> = ({ item, mode, cardY, leftPx, rightPx, words, theme, intensity }) => {
  const frame = useCurrentFrame();
  const { fps, durationInFrames } = useVideoConfig();
  const pres = useUnifiedPresence(frame, fps, item.from, item.to, intensity);
  if (!pres.visible) return null;

  const t = frame / fps;
  const tok = getMotionTokens(intensity);
  const progress = Math.min(1, Math.max(0, (t - item.from) / Math.max(0.5, item.to - item.from)));

  const customKey = item.component || item.type;
  const CustomComp = CUSTOM_VISUALS[customKey];
  if (CustomComp) {
    return (
      <div
        style={{
          position: "absolute",
          inset: 0,
          opacity: pres.opacity,
          zIndex: 35,
          pointerEvents: "none",
        }}
      >
        <CustomComp
          t={t}
          frame={frame}
          fps={fps}
          duration={durationInFrames / fps}
          from={item.from}
          to={item.to}
          words={words ?? []}
          theme={theme}
          intensity={intensity}
          data={item.data}
        />
      </div>
    );
  }

  // =========================================================================
  // COMPACT HUD MODE (During live screen demos — leaves screen 100% readable!)
  // =========================================================================
  if (mode === "hud") {
    const hudBox: React.CSSProperties = {
      position: "absolute",
      left: 36,
      right: 36,
      top: cardY,
      display: "flex",
      justifyContent: "center",
      opacity: pres.opacity,
      transform: `translateY(-50%) translateY(${pres.translateY * 0.7}px) scale(${pres.scale})`,
      zIndex: 38,
      pointerEvents: "none",
    };

    const pillStyle: React.CSSProperties = {
      display: "flex",
      alignItems: "center",
      gap: 18,
      padding: "16px 28px",
      borderRadius: 999,
      background: "rgba(12, 13, 18, 0.94)",
      border: `1.5px solid ${theme.accent_border}`,
      boxShadow: `0 20px 48px rgba(0,0,0,0.62), 0 0 24px ${theme.accent}22`,
      maxWidth: 960,
    };

    // COMPACT HUD LIST / DIAGRAM STEPPER
    if (
      item.type === "build_list" ||
      item.type === "cycle_loop" ||
      item.type === "architecture_grid" ||
      item.type === "step_pipeline" ||
      item.type === "parallel_flow"
    ) {
      const listItems = (item.items || []).slice(0, 4);
      const activeIdx = Math.min(
        Math.max(0, listItems.length - 1),
        Math.floor(progress * Math.max(1, listItems.length) * 1.15),
      );
      const curParsed = splitLabelSub(listItems[activeIdx] || item.label || "");
      return (
        <div style={hudBox}>
          <div style={pillStyle}>
            {item.type === "cycle_loop" ? (
              <LoopIcon color={theme.accent} size={28} deg={frame * 4} />
            ) : (
              <span
                style={{
                  padding: "6px 14px",
                  borderRadius: 999,
                  background: theme.accent,
                  color: theme.accent_ink,
                  fontFamily: FONTS.mono,
                  fontWeight: 700,
                  fontSize: 20,
                }}
              >
                {item.type === "parallel_flow" ? `${listItems.length}×` : `${activeIdx + 1}/${Math.max(1, listItems.length)}`}
              </span>
            )}
            <span style={{ fontFamily: FONTS.display, fontWeight: 800, fontSize: 30, color: theme.text }}>
              {curParsed.title}
              {curParsed.sub ? <span style={{ color: theme.muted, fontWeight: 600 }}> · {curParsed.sub}</span> : null}
            </span>
            <div style={{ display: "flex", gap: 6, marginLeft: 4 }}>
              {listItems.map((_, di) => (
                <span
                  key={di}
                  style={{
                    width: di === activeIdx || item.type === "parallel_flow" ? 20 : 8,
                    height: 8,
                    borderRadius: 999,
                    background: di <= activeIdx || item.type === "parallel_flow" ? theme.accent : "rgba(255,255,255,0.22)",
                  }}
                />
              ))}
            </div>
          </div>
        </div>
      );
    }

    if (item.type === "before_after") {
      return (
        <div style={hudBox}>
          <div style={pillStyle}>
            <span style={{ fontFamily: FONTS.heading, fontWeight: 700, fontSize: 28, color: theme.muted, textDecoration: "line-through" }}>
              {item.before_val || ""}
            </span>
            <span style={{ fontFamily: FONTS.mono, fontWeight: 700, fontSize: 24, color: theme.accent }}>→</span>
            <span
              style={{
                padding: "6px 18px",
                borderRadius: 999,
                background: theme.accent,
                color: theme.accent_ink,
                fontFamily: FONTS.heading,
                fontWeight: 700,
                fontSize: 30,
              }}
            >
              {item.after_val || ""}
            </span>
          </div>
        </div>
      );
    }

    if (item.type === "number_counter") {
      const v0 = item.from_val ?? 0;
      const v1 = item.to_val ?? 100;
      const rollP = interpolate(t, [item.from, item.from + 0.85], [0, 1], {
        easing: Easing.out(Easing.cubic),
        extrapolateLeft: "clamp",
        extrapolateRight: "clamp",
      });
      const cur = Math.round(v0 + (v1 - v0) * rollP).toLocaleString();
      return (
        <div style={hudBox}>
          <div style={pillStyle}>
            <span
              style={{
                padding: "6px 18px",
                borderRadius: 999,
                background: theme.accent,
                color: theme.accent_ink,
                fontFamily: FONTS.heading,
                fontWeight: 700,
                fontSize: 34,
              }}
            >
              {item.prefix || ""}
              {cur}
              {item.suffix || ""}
            </span>
            <span style={{ fontFamily: FONTS.display, fontWeight: 700, fontSize: 28, color: theme.text }}>
              {item.label || ""}
            </span>
          </div>
        </div>
      );
    }

    // `keyword_pop`, `stat_badge`, `callout_card` in sleek HUD bar
    const badgeTxt = item.type === "callout_card" ? (item.label || "KEY") : (item.text || "");
    const mainTxt = item.type === "callout_card" ? (item.text || "") : (item.label || item.subtext || "");
    return (
      <div style={hudBox}>
        <div style={pillStyle}>
          <SparkIcon color={theme.accent} size={26} />
          <span style={{ fontFamily: FONTS.heading, fontWeight: 700, fontSize: 32, color: theme.accent }}>
            {badgeTxt}
          </span>
          {mainTxt ? (
            <span style={{ fontFamily: FONTS.display, fontWeight: 700, fontSize: 27, color: theme.text }}>
              {mainTxt}
            </span>
          ) : null}
        </div>
      </div>
    );
  }

  // =========================================================================
  // FULL STUDIO STAGE MODE (Rich dimensional scenes above morphed camera card!)
  // =========================================================================
  const symPad = Math.max(48, Math.min(leftPx, rightPx));
  const stageContainer: React.CSSProperties =
    mode === "stage"
      ? {
          position: "absolute",
          left: 48,
          right: 48,
          top: 84,
          height: 812,
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          opacity: pres.opacity,
          transform: `translateY(${pres.translateY}px) scale(${pres.scale})`,
          zIndex: 32,
          pointerEvents: "none",
        }
      : {
          position: "absolute",
          left: symPad,
          right: symPad,
          top: cardY,
          display: "flex",
          justifyContent: "center",
          opacity: pres.opacity,
          transform: `translateY(-50%) translateY(${pres.translateY}px) scale(${pres.scale})`,
          zIndex: 34,
          pointerEvents: "none",
        };

  const bentoCard: React.CSSProperties = {
    background: `linear-gradient(165deg, ${theme.surface_alt} 0%, ${theme.surface_solid} 100%)`,
    border: `2px solid ${theme.accent_border}`,
    boxShadow: `0 28px 68px rgba(0, 0, 0, 0.55), 0 0 42px ${theme.accent}18, inset 0 1px 0 rgba(255,255,255,0.14)`,
    borderRadius: 36,
  };

  if (item.type === "before_after") {
    const showVerdict = item.verdict === true;
    const revealAfter = spring({
      frame: Math.max(0, Math.round((t - (item.from + 0.32)) * fps)),
      fps,
      config: { damping: tok.damping, stiffness: tok.stiffness },
    });
    return (
      <div style={stageContainer}>
        <div style={{ width: "100%", display: "grid", gridTemplateColumns: "1fr 1fr", gap: 22, alignItems: "stretch" }}>
          {/* LEFT CARD */}
          <div
            style={{
              background: theme.surface_solid,
              border: `1.5px solid ${theme.border}`,
              borderRadius: 30,
              padding: "34px 30px",
              display: "flex",
              flexDirection: "column",
              justifyContent: "space-between",
              gap: 22,
              boxShadow: "0 20px 48px rgba(0,0,0,0.45)",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
              <span style={{ fontFamily: FONTS.mono, fontSize: 22, fontWeight: 700, color: theme.muted, letterSpacing: "0.08em" }}>
                {item.before_label || "OPTION A"}
              </span>
              {showVerdict ? (
                <div
                  style={{
                    width: 44,
                    height: 44,
                    borderRadius: 13,
                    background: "rgba(239, 68, 68, 0.16)",
                    border: "1.5px solid rgba(239, 68, 68, 0.38)",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                  }}
                >
                  <CrossIcon color="#F87171" size={20} />
                </div>
              ) : null}
            </div>
            <div style={{ position: "relative", alignSelf: "flex-start" }}>
              <span
                style={{
                  fontFamily: FONTS.heading,
                  fontSize: 54,
                  fontWeight: 700,
                  color: showVerdict ? theme.muted : theme.text,
                  lineHeight: 1.08,
                  letterSpacing: "-0.03em",
                }}
              >
                {item.before_val || ""}
              </span>
              {showVerdict ? (
                <div
                  style={{
                    position: "absolute",
                    left: -6,
                    right: -6,
                    top: "52%",
                    height: 5,
                    borderRadius: 4,
                    background: "#F87171",
                    width: `${Math.round(revealAfter * 104)}%`,
                    transform: "rotate(-4deg)",
                  }}
                />
              ) : null}
            </div>
          </div>

          {/* RIGHT CARD */}
          <div
            style={{
              ...bentoCard,
              padding: "34px 30px",
              borderRadius: 30,
              display: "flex",
              flexDirection: "column",
              justifyContent: "space-between",
              gap: 22,
              opacity: 0.25 + 0.75 * revealAfter,
              transform: `translateY(${(1 - revealAfter) * 20}px) scale(${0.96 + 0.04 * revealAfter})`,
            }}
          >
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
              <span style={{ fontFamily: FONTS.mono, fontSize: 22, fontWeight: 700, color: theme.accent, letterSpacing: "0.08em" }}>
                {item.after_label || "OPTION B"}
              </span>
              {showVerdict ? (
                <div
                  style={{
                    width: 44,
                    height: 44,
                    borderRadius: 13,
                    background: theme.accent,
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    boxShadow: `0 0 20px ${theme.accent}66`,
                  }}
                >
                  <CheckIcon color={theme.accent_ink} size={22} />
                </div>
              ) : null}
            </div>
            <span
              style={{
                fontFamily: FONTS.heading,
                fontSize: 56,
                fontWeight: 700,
                color: theme.text,
                lineHeight: 1.08,
                letterSpacing: "-0.03em",
              }}
            >
              <span style={{ color: theme.accent }}>{item.after_val || ""}</span>
            </span>
          </div>
        </div>
      </div>
    );
  }

  if (item.type === "number_counter") {
    const v0 = item.from_val ?? 0;
    const v1 = item.to_val ?? 100;
    const rollDur = Math.min(1.1, Math.max(0.45, (item.to - item.from) * 0.55));
    const p = interpolate(t, [item.from, item.from + rollDur], [0, 1], {
      easing: Easing.out(Easing.cubic),
      extrapolateLeft: "clamp",
      extrapolateRight: "clamp",
    });
    const curVal = v0 + (v1 - v0) * p;
    const formatted = Number.isInteger(v1) ? Math.round(curVal).toLocaleString() : curVal.toFixed(1);
    const radius = 84;
    const circ = 2 * Math.PI * radius;

    return (
      <div style={stageContainer}>
        <div
          style={{
            ...bentoCard,
            width: "100%",
            padding: "46px 52px",
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 40,
          }}
        >
          <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            <span style={{ fontFamily: FONTS.mono, fontWeight: 700, fontSize: 22, letterSpacing: "0.09em", color: theme.accent }}>
              VERIFIED RESULT
            </span>
            <span
              style={{
                fontFamily: FONTS.heading,
                fontWeight: 700,
                fontSize: 118,
                letterSpacing: "-0.04em",
                lineHeight: 0.95,
                color: theme.text,
              }}
            >
              <span style={{ color: theme.accent }}>{item.prefix || ""}</span>
              {formatted}
              <span style={{ fontSize: 64, color: theme.accent }}>{item.suffix || ""}</span>
            </span>
            {item.label ? (
              <span style={{ fontFamily: FONTS.display, fontWeight: 700, fontSize: 32, color: theme.muted }}>
                {item.label}
              </span>
            ) : null}
          </div>

          <svg width="204" height="204" viewBox="0 0 204 204" style={{ flexShrink: 0 }}>
            <circle cx="102" cy="102" r={radius} stroke="rgba(255,255,255,0.10)" strokeWidth="16" fill="none" />
            <circle
              cx="102"
              cy="102"
              r={radius}
              stroke={theme.accent}
              strokeWidth="16"
              fill="none"
              strokeLinecap="round"
              strokeDasharray={circ}
              strokeDashoffset={circ * (1 - p * 0.92)}
              transform="rotate(-90 102 102)"
            />
          </svg>
        </div>
      </div>
    );
  }

  if (item.type === "cycle_loop") {
    const rawNodes = (item.items && item.items.length >= 2 ? item.items : ["Plan", "Execute", "Verify"]).slice(0, 4);
    const nNodes = rawNodes.length;
    const cw = 908;
    const ch = 548;
    const cx = cw / 2;
    const cy = 278;
    const rx = nNodes === 4 ? 268 : 262;
    const ry = nNodes === 4 ? 192 : 178;

    const sweepTurns = interpolate(progress, [0, 1], [0.06, 1.48], {
      extrapolateLeft: "clamp",
      extrapolateRight: "clamp",
    });
    const drawFrac = Math.min(1, sweepTurns * 1.08);
    const cometAngle = (sweepTurns % 1) * Math.PI * 2;
    const cometX = cx + rx * Math.sin(cometAngle);
    const cometY = cy - ry * Math.cos(cometAngle);
    const trailAngle = ((sweepTurns - 0.045 + 2) % 1) * Math.PI * 2;
    const trailX = cx + rx * Math.sin(trailAngle);
    const trailY = cy - ry * Math.cos(trailAngle);

    const orbitPath = `M ${cx} ${cy - ry} A ${rx} ${ry} 0 1 1 ${cx - 0.05} ${cy - ry} Z`;

    return (
      <div style={stageContainer}>
        <div
          style={{
            ...bentoCard,
            width: "100%",
            padding: "30px 42px 34px",
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            gap: 8,
            position: "relative",
            overflow: "hidden",
          }}
        >
          <div
            style={{
              position: "absolute",
              left: "50%",
              top: "54%",
              width: 520,
              height: 420,
              transform: "translate(-50%, -50%)",
              background: `radial-gradient(circle, ${theme.accent}22 0%, rgba(0,0,0,0) 70%)`,
              pointerEvents: "none",
            }}
          />

          <div style={{ width: "100%", display: "flex", alignItems: "center", justifyContent: "space-between" }}>
            <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
              <LoopIcon color={theme.accent} size={26} deg={frame * 2.4} />
              <span
                style={{
                  fontFamily: FONTS.mono,
                  fontWeight: 700,
                  fontSize: 21,
                  letterSpacing: "0.09em",
                  textTransform: "uppercase",
                  color: theme.accent,
                }}
              >
                {item.label || "AUTONOMOUS LOOP"}
              </span>
            </div>
            <span
              style={{
                fontFamily: FONTS.mono,
                fontWeight: 700,
                fontSize: 19,
                letterSpacing: "0.06em",
                color: theme.muted,
              }}
            >
              CONTINUOUS CYCLE ↻
            </span>
          </div>

          <div style={{ position: "relative", width: cw, height: ch }}>
            <svg width={cw} height={ch} viewBox={`0 0 ${cw} ${ch}`} style={{ position: "absolute", inset: 0, zIndex: 1 }}>
              <path d={orbitPath} fill="none" stroke="rgba(255,255,255,0.11)" strokeWidth="5" />
              <path d={orbitPath} fill="none" stroke="rgba(255,255,255,0.06)" strokeWidth="18" />

              <path
                d={orbitPath}
                pathLength={1000}
                fill="none"
                stroke={theme.accent}
                strokeWidth="6"
                strokeLinecap="round"
                strokeDasharray={1000}
                strokeDashoffset={1000 * (1 - drawFrac)}
                style={{ filter: `drop-shadow(0 0 12px ${theme.accent})` }}
              />

              {rawNodes.map((_, idx) => {
                const midTheta = ((idx + 0.5) / nNodes) * Math.PI * 2;
                const mx = cx + rx * Math.sin(midTheta);
                const my = cy - ry * Math.cos(midTheta);
                const tx = rx * Math.cos(midTheta);
                const ty = ry * Math.sin(midTheta);
                const deg = (Math.atan2(ty, tx) * 180) / Math.PI;
                const arrowActive = sweepTurns >= (idx + 0.42) / nNodes;
                return (
                  <g
                    key={idx}
                    transform={`translate(${mx.toFixed(1)}, ${my.toFixed(1)}) rotate(${deg.toFixed(1)})`}
                    opacity={arrowActive ? 1 : 0.28}
                  >
                    <circle r="16" fill={theme.surface_solid} stroke={arrowActive ? theme.accent : theme.border} strokeWidth="2" />
                    <path
                      d="M -4 -6 L 6 0 L -4 6"
                      fill="none"
                      stroke={arrowActive ? theme.accent : theme.muted}
                      strokeWidth="3"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </g>
                );
              })}

              <circle
                cx={cx}
                cy={cy}
                r="82"
                fill={`${theme.accent}12`}
                stroke={theme.accent_border}
                strokeWidth="1.8"
              />
              <circle
                cx={cx}
                cy={cy}
                r="68"
                fill="none"
                stroke={theme.accent}
                strokeWidth="2.4"
                strokeDasharray="12 10"
                opacity={0.75}
                transform={`rotate(${(frame * 1.8).toFixed(1)} ${cx} ${cy})`}
              />

              <circle cx={trailX} cy={trailY} r="7" fill={theme.accent} opacity={0.42} />
              <circle cx={cometX} cy={cometY} r="18" fill={theme.accent} opacity={0.26} />
              <circle cx={cometX} cy={cometY} r="9.5" fill={theme.accent} />
              <circle cx={cometX} cy={cometY} r="4.5" fill="#FFFFFF" />
            </svg>

            <div
              style={{
                position: "absolute",
                left: cx,
                top: cy,
                transform: "translate(-50%, -50%)",
                width: 112,
                height: 112,
                borderRadius: 999,
                background: theme.surface_solid,
                border: `2px solid ${theme.accent}`,
                boxShadow: `0 14px 34px rgba(0,0,0,0.55), 0 0 24px ${theme.accent}44`,
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                justifyContent: "center",
                gap: 4,
                zIndex: 3,
              }}
            >
              <LoopIcon color={theme.accent} size={28} deg={frame * 2.2} />
              <span
                style={{
                  fontFamily: FONTS.mono,
                  fontWeight: 700,
                  fontSize: 17,
                  letterSpacing: "0.08em",
                  color: theme.text,
                  textTransform: "uppercase",
                }}
              >
                {item.center_label || "AGENT"}
              </span>
            </div>

            {rawNodes.map((rawTxt, idx) => {
              const theta = (idx / nNodes) * Math.PI * 2;
              const nx = cx + rx * Math.sin(theta);
              const ny = cy - ry * Math.cos(theta);
              const parsed = splitLabelSub(rawTxt);
              const trigAt = item.from + (idx / Math.max(1, nNodes + 0.35)) * Math.max(0.8, item.to - item.from - 0.3);
              const reached = t >= trigAt;
              const nodePop = reached
                ? spring({
                    frame: Math.max(0, Math.round((t - trigAt) * fps)),
                    fps,
                    config: { damping: tok.damping, stiffness: tok.stiffness + 20 },
                  })
                : 0;
              const normComet = ((sweepTurns % 1) * nNodes) % nNodes;
              const dist = Math.min(Math.abs(normComet - idx), nNodes - Math.abs(normComet - idx));
              const isHot = reached && (dist < 0.55 || sweepTurns >= 1.0);

              return (
                <div
                  key={idx}
                  style={{
                    position: "absolute",
                    left: nx,
                    top: ny,
                    transform: `translate(-50%, -50%) scale(${reached ? 0.86 + 0.14 * nodePop : 0.88})`,
                    padding: "16px 24px",
                    borderRadius: 24,
                    background: isHot ? theme.surface_alt : theme.surface_solid,
                    border: `2px solid ${isHot ? theme.accent : theme.border}`,
                    boxShadow: isHot
                      ? `0 20px 44px rgba(0,0,0,0.58), 0 0 28px ${theme.accent}44`
                      : "0 14px 30px rgba(0,0,0,0.45)",
                    display: "flex",
                    alignItems: "center",
                    gap: 14,
                    minWidth: 210,
                    maxWidth: nNodes === 4 ? 276 : 310,
                    zIndex: 3,
                  }}
                >
                  <span
                    style={{
                      width: 42,
                      height: 42,
                      borderRadius: 13,
                      background: reached ? theme.accent : "rgba(255,255,255,0.08)",
                      color: reached ? theme.accent_ink : theme.muted,
                      fontFamily: FONTS.mono,
                      fontWeight: 700,
                      fontSize: 21,
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "center",
                      flexShrink: 0,
                      opacity: reached ? 1 : 0.45,
                    }}
                  >
                    0{idx + 1}
                  </span>
                  <div style={{ display: "flex", flexDirection: "column", gap: 2, opacity: reached ? 1 : 0.45 }}>
                    <span
                      style={{
                        fontFamily: FONTS.display,
                        fontWeight: 800,
                        fontSize: 29,
                        letterSpacing: "-0.02em",
                        lineHeight: 1.08,
                        color: theme.text,
                      }}
                    >
                      {parsed.title}
                    </span>
                    {parsed.sub ? (
                      <span
                        style={{
                          fontFamily: FONTS.mono,
                          fontWeight: 600,
                          fontSize: 17,
                          color: theme.accent,
                        }}
                      >
                        {parsed.sub}
                      </span>
                    ) : null}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    );
  }

  if (item.type === "architecture_grid") {
    const rawParts = (item.items && item.items.length >= 2
      ? item.items
      : ["Brain · Model", "Desk · Context", "Toolbox · Tools", "Playbook · Skills"]
    ).slice(0, 4);
    const span = Math.max(0.8, item.to - item.from - 0.45);

    return (
      <div style={stageContainer}>
        <div
          style={{
            ...bentoCard,
            width: "100%",
            padding: "34px 40px 38px",
            display: "flex",
            flexDirection: "column",
            gap: 22,
            position: "relative",
            overflow: "hidden",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
            <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
              <SparkIcon color={theme.accent} size={24} />
              <span
                style={{
                  fontFamily: FONTS.mono,
                  fontWeight: 700,
                  fontSize: 21,
                  letterSpacing: "0.09em",
                  textTransform: "uppercase",
                  color: theme.accent,
                }}
              >
                {item.label || "SYSTEM ARCHITECTURE"}
              </span>
            </div>
            <span style={{ fontFamily: FONTS.mono, fontWeight: 700, fontSize: 19, color: theme.muted }}>
              {rawParts.length} MODULES
            </span>
          </div>

          <div style={{ position: "relative", width: "100%" }}>
            <svg
              width="916"
              height="512"
              viewBox="0 0 916 512"
              style={{ position: "absolute", inset: 0, pointerEvents: "none" }}
            >
              {[
                "M 458 256 L 220 120",
                "M 458 256 L 696 120",
                "M 458 256 L 220 392",
                "M 458 256 L 696 392",
              ].map((dPath, li) => (
                <path
                  key={li}
                  d={dPath}
                  pathLength={100}
                  stroke={theme.accent}
                  strokeWidth="3.5"
                  strokeDasharray="8 8"
                  opacity={t >= item.from + (li * span) / Math.max(1, rawParts.length) ? 0.65 : 0.16}
                />
              ))}
            </svg>

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 24, position: "relative", zIndex: 2 }}>
              {rawParts.map((rawTxt, idx) => {
                const parsed = splitLabelSub(rawTxt);
                const itAt = item.from + (idx * span) / Math.max(1, rawParts.length);
                const on = t >= itAt;
                const ip = on
                  ? spring({
                      frame: Math.max(0, Math.round((t - itAt) * fps)),
                      fps,
                      config: { damping: tok.damping, stiffness: tok.stiffness },
                    })
                  : 0;
                return (
                  <div
                    key={idx}
                    style={{
                      padding: "28px 30px",
                      borderRadius: 28,
                      background: on ? theme.surface_alt : theme.surface_solid,
                      border: `2px solid ${on ? theme.accent : theme.border}`,
                      boxShadow: on ? `0 20px 44px rgba(0,0,0,0.48), 0 0 24px ${theme.accent}28` : "0 12px 28px rgba(0,0,0,0.36)",
                      display: "flex",
                      flexDirection: "column",
                      justifyContent: "space-between",
                      gap: 20,
                      minHeight: 238,
                      transform: `scale(${on ? 0.94 + 0.06 * ip : 0.96})`,
                    }}
                  >
                    <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", opacity: on ? 1 : 0.42 }}>
                      <div
                        style={{
                          width: 54,
                          height: 54,
                          borderRadius: 16,
                          background: on ? `${theme.accent}22` : "rgba(255,255,255,0.05)",
                          border: `1.5px solid ${on ? theme.accent : theme.border}`,
                          display: "flex",
                          alignItems: "center",
                          justifyContent: "center",
                        }}
                      >
                        <PartGlyph index={idx} color={on ? theme.accent : theme.muted} size={30} />
                      </div>
                      <span
                        style={{
                          padding: "6px 14px",
                          borderRadius: 999,
                          background: on ? theme.accent : "rgba(255,255,255,0.08)",
                          color: on ? theme.accent_ink : theme.muted,
                          fontFamily: FONTS.mono,
                          fontWeight: 700,
                          fontSize: 20,
                        }}
                      >
                        0{idx + 1}
                      </span>
                    </div>
                    <div style={{ display: "flex", flexDirection: "column", gap: 6, opacity: on ? 1 : 0.42 }}>
                      <span
                        style={{
                          fontFamily: FONTS.heading,
                          fontWeight: 700,
                          fontSize: 40,
                          letterSpacing: "-0.025em",
                          lineHeight: 1.05,
                          color: theme.text,
                        }}
                      >
                        {parsed.title}
                      </span>
                      {parsed.sub ? (
                        <span
                          style={{
                            fontFamily: FONTS.display,
                            fontWeight: 700,
                            fontSize: 24,
                            color: on ? theme.accent : theme.muted,
                          }}
                        >
                          {parsed.sub}
                        </span>
                      ) : null}
                    </div>
                  </div>
                );
              })}
            </div>

            <div
              style={{
                position: "absolute",
                left: "50%",
                top: "50%",
                transform: "translate(-50%, -50%)",
                padding: "10px 22px",
                borderRadius: 999,
                background: theme.accent,
                color: theme.accent_ink,
                fontFamily: FONTS.mono,
                fontWeight: 700,
                fontSize: 18,
                letterSpacing: "0.08em",
                boxShadow: `0 12px 28px rgba(0,0,0,0.6), 0 0 22px ${theme.accent}`,
                zIndex: 5,
              }}
            >
              {item.center_label || "AGENT"}
            </div>
          </div>
        </div>
      </div>
    );
  }

  if (item.type === "parallel_flow") {
    const branches = (item.items && item.items.length >= 2
      ? item.items
      : ["Scout · Research", "Rival · Competitors", "Ledger · Context"]
    ).slice(0, 4);
    const nB = branches.length;
    const cableProgress = interpolate(progress, [0, 0.42], [0, 1], {
      easing: Easing.out(Easing.cubic),
      extrapolateLeft: "clamp",
      extrapolateRight: "clamp",
    });
    const pulseT = ((t - item.from) * 1.15) % 1;

    return (
      <div style={stageContainer}>
        <div
          style={{
            ...bentoCard,
            width: "100%",
            padding: "34px 40px 36px",
            display: "flex",
            flexDirection: "column",
            gap: 22,
            position: "relative",
            overflow: "hidden",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
            <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
              <SparkIcon color={theme.accent} size={24} />
              <span
                style={{
                  fontFamily: FONTS.mono,
                  fontWeight: 700,
                  fontSize: 21,
                  letterSpacing: "0.09em",
                  textTransform: "uppercase",
                  color: theme.accent,
                }}
              >
                {item.label || "PARALLEL EXECUTION"}
              </span>
            </div>
            {item.target_label ? (
              <span
                style={{
                  padding: "7px 18px",
                  borderRadius: 999,
                  background: `${theme.accent}22`,
                  border: `1.5px solid ${theme.accent_border}`,
                  fontFamily: FONTS.mono,
                  fontWeight: 700,
                  fontSize: 18,
                  color: theme.accent,
                }}
              >
                → {item.target_label}
              </span>
            ) : null}
          </div>

          <div style={{ display: "flex", alignItems: "center", width: "100%", height: 488 }}>
            <div
              style={{
                width: 248,
                padding: "32px 24px",
                borderRadius: 28,
                background: theme.surface_alt,
                border: `2px solid ${theme.accent}`,
                boxShadow: `0 20px 44px rgba(0,0,0,0.5), 0 0 28px ${theme.accent}33`,
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                textAlign: "center",
                gap: 14,
                flexShrink: 0,
              }}
            >
              <div
                style={{
                  width: 62,
                  height: 62,
                  borderRadius: 20,
                  background: theme.accent,
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  boxShadow: `0 0 22px ${theme.accent}88`,
                }}
              >
                <PartGlyph index={0} color={theme.accent_ink} size={34} />
              </div>
              <span
                style={{
                  fontFamily: FONTS.heading,
                  fontWeight: 700,
                  fontSize: 32,
                  lineHeight: 1.08,
                  color: theme.text,
                }}
              >
                {item.source_label || "Main Agent"}
              </span>
              <span style={{ fontFamily: FONTS.mono, fontWeight: 700, fontSize: 17, color: theme.accent }}>
                DISPATCHES {nB}×
              </span>
            </div>

            <svg width="156" height="488" viewBox="0 0 156 488" style={{ flexShrink: 0 }}>
              {branches.map((_, bi) => {
                const yStart = 244;
                const slotH = 488 / nB;
                const yEnd = slotH * (bi + 0.5);
                const dCurve = `M 0 ${yStart} C 78 ${yStart}, 78 ${yEnd}, 156 ${yEnd}`;
                const u = pulseT;
                const omt = 1 - u;
                const px = 3 * omt * omt * u * 78 + 3 * omt * u * u * 78 + u * u * u * 156;
                const py =
                  omt * omt * omt * yStart +
                  3 * omt * omt * u * yStart +
                  3 * omt * u * u * yEnd +
                  u * u * u * yEnd;

                return (
                  <g key={bi}>
                    <path d={dCurve} fill="none" stroke="rgba(255,255,255,0.12)" strokeWidth="4" />
                    <path
                      d={dCurve}
                      pathLength={100}
                      fill="none"
                      stroke={theme.accent}
                      strokeWidth="4.5"
                      strokeDasharray={100}
                      strokeDashoffset={100 * (1 - cableProgress)}
                    />
                    {cableProgress > 0.35 ? (
                      <>
                        <circle cx={px} cy={py} r="12" fill={theme.accent} opacity={0.28} />
                        <circle cx={px} cy={py} r="6.5" fill={theme.accent} />
                        <circle cx={px} cy={py} r="3" fill="#FFFFFF" />
                      </>
                    ) : null}
                  </g>
                );
              })}
            </svg>

            <div
              style={{
                flex: 1,
                height: "100%",
                display: "flex",
                flexDirection: "column",
                justifyContent: "space-around",
                gap: 14,
              }}
            >
              {branches.map((rawTxt, bi) => {
                const parsed = splitLabelSub(rawTxt);
                const bPop = spring({
                  frame: Math.max(0, Math.round((t - (item.from + 0.16 + bi * 0.06)) * fps)),
                  fps,
                  config: { damping: tok.damping, stiffness: tok.stiffness + 20 },
                });
                return (
                  <div
                    key={bi}
                    style={{
                      padding: "20px 26px",
                      borderRadius: 24,
                      background: theme.surface_alt,
                      border: `2px solid ${theme.accent_border}`,
                      boxShadow: `0 16px 36px rgba(0,0,0,0.44), 0 0 20px ${theme.accent}18`,
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: 16,
                      opacity: 0.25 + 0.75 * bPop,
                      transform: `translateX(${(1 - bPop) * 24}px)`,
                    }}
                  >
                    <div style={{ display: "flex", alignItems: "center", gap: 16 }}>
                      <span
                        style={{
                          width: 44,
                          height: 44,
                          borderRadius: 14,
                          background: theme.accent,
                          color: theme.accent_ink,
                          fontFamily: FONTS.mono,
                          fontWeight: 700,
                          fontSize: 20,
                          display: "flex",
                          alignItems: "center",
                          justifyContent: "center",
                          flexShrink: 0,
                        }}
                      >
                        0{bi + 1}
                      </span>
                      <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                        <span
                          style={{
                            fontFamily: FONTS.display,
                            fontWeight: 800,
                            fontSize: 31,
                            lineHeight: 1.1,
                            color: theme.text,
                          }}
                        >
                          {parsed.title}
                        </span>
                        {parsed.sub ? (
                          <span style={{ fontFamily: FONTS.mono, fontWeight: 600, fontSize: 18, color: theme.muted }}>
                            {parsed.sub}
                          </span>
                        ) : null}
                      </div>
                    </div>
                    <span
                      style={{
                        padding: "6px 12px",
                        borderRadius: 999,
                        background: `${theme.accent}20`,
                        color: theme.accent,
                        fontFamily: FONTS.mono,
                        fontWeight: 700,
                        fontSize: 16,
                      }}
                    >
                      LIVE ●
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </div>
    );
  }

  if (item.type === "step_pipeline") {
    const steps = (item.items && item.items.length >= 2 ? item.items : ["Trigger", "Agent Action", "Ready Output"]).slice(0, 4);
    const span = Math.max(0.8, item.to - item.from - 0.45);
    return (
      <div style={stageContainer}>
        <div
          style={{
            ...bentoCard,
            width: "100%",
            padding: "36px 44px",
            display: "flex",
            flexDirection: "column",
            gap: 18,
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 4 }}>
            <SparkIcon color={theme.accent} size={24} />
            <span
              style={{
                fontFamily: FONTS.mono,
                fontWeight: 700,
                fontSize: 21,
                letterSpacing: "0.09em",
                textTransform: "uppercase",
                color: theme.accent,
              }}
            >
              {item.label || "WORKFLOW PIPELINE"}
            </span>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 0 }}>
            {steps.map((rawTxt, idx) => {
              const parsed = splitLabelSub(rawTxt);
              const stAt = item.from + (idx * span) / Math.max(1, steps.length);
              const on = t >= stAt;
              const sp = on
                ? spring({
                    frame: Math.max(0, Math.round((t - stAt) * fps)),
                    fps,
                    config: { damping: tok.damping, stiffness: tok.stiffness },
                  })
                : 0;
              return (
                <React.Fragment key={idx}>
                  <div
                    style={{
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      padding: "20px 28px",
                      borderRadius: 24,
                      background: on ? theme.surface_alt : theme.surface_solid,
                      border: `2px solid ${on ? theme.accent : theme.border}`,
                      opacity: on ? 0.35 + 0.65 * sp : 0.28,
                      transform: `translateY(${(1 - sp) * 14}px)`,
                    }}
                  >
                    <div style={{ display: "flex", alignItems: "center", gap: 20 }}>
                      <span
                        style={{
                          width: 46,
                          height: 46,
                          borderRadius: 14,
                          background: on ? theme.accent : "rgba(255,255,255,0.08)",
                          color: on ? theme.accent_ink : theme.muted,
                          fontFamily: FONTS.mono,
                          fontWeight: 700,
                          fontSize: 21,
                          display: "flex",
                          alignItems: "center",
                          justifyContent: "center",
                        }}
                      >
                        0{idx + 1}
                      </span>
                      <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                        <span style={{ fontFamily: FONTS.display, fontWeight: 800, fontSize: 34, color: theme.text }}>
                          {parsed.title}
                        </span>
                        {parsed.sub ? (
                          <span style={{ fontFamily: FONTS.mono, fontWeight: 600, fontSize: 19, color: theme.accent }}>
                            {parsed.sub}
                          </span>
                        ) : null}
                      </div>
                    </div>
                    {on ? <CheckIcon color={theme.accent} size={28} /> : null}
                  </div>
                  {idx < steps.length - 1 ? (
                    <div style={{ display: "flex", justifyContent: "flex-start", paddingLeft: 49, height: 26 }}>
                      <div
                        style={{
                          width: 4,
                          height: "100%",
                          background: t >= stAt + 0.25 ? theme.accent : "rgba(255,255,255,0.14)",
                          boxShadow: t >= stAt + 0.25 ? `0 0 12px ${theme.accent}` : "none",
                        }}
                      />
                    </div>
                  ) : null}
                </React.Fragment>
              );
            })}
          </div>
        </div>
      </div>
    );
  }

  if (item.type === "build_list") {
    const listItems = (item.items || []).slice(0, 4);
    const span = Math.max(0.8, item.to - item.from - 0.55);
    return (
      <div style={stageContainer}>
        <div
          style={{
            ...bentoCard,
            padding: "38px 44px",
            width: "100%",
            display: "flex",
            flexDirection: "column",
            gap: 20,
          }}
        >
          {item.label ? (
            <div style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 4 }}>
              <SparkIcon color={theme.accent} size={24} />
              <span
                style={{
                  fontFamily: FONTS.mono,
                  fontWeight: 700,
                  fontSize: 22,
                  letterSpacing: "0.09em",
                  textTransform: "uppercase",
                  color: theme.accent,
                }}
              >
                {item.label}
              </span>
            </div>
          ) : null}
          <div style={{ position: "relative", display: "flex", flexDirection: "column", gap: 16 }}>
            {listItems.map((txt, idx) => {
              const itAt = item.from + (idx * span) / Math.max(1, listItems.length);
              const on = t >= itAt;
              const ip = on
                ? spring({
                    frame: Math.max(0, Math.round((t - itAt) * fps)),
                    fps,
                    config: { damping: tok.damping, stiffness: tok.stiffness },
                  })
                : 0;
              return (
                <div
                  key={idx}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: 22,
                    padding: "20px 26px",
                    borderRadius: 24,
                    background: on ? "rgba(255,255,255,0.05)" : "transparent",
                    border: `1.5px solid ${on ? theme.accent_border : theme.border}`,
                    opacity: on ? 0.3 + 0.7 * ip : 0.25,
                    transform: `translateX(${on ? (1 - ip) * 24 : 12}px)`,
                  }}
                >
                  <span
                    style={{
                      width: 48,
                      height: 48,
                      borderRadius: 15,
                      background: on ? theme.accent : theme.surface_solid,
                      color: on ? theme.accent_ink : theme.muted,
                      fontFamily: FONTS.mono,
                      fontWeight: 700,
                      fontSize: 23,
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "center",
                      flexShrink: 0,
                      boxShadow: on ? `0 0 18px ${theme.accent}55` : "none",
                    }}
                  >
                    0{idx + 1}
                  </span>
                  <span
                    style={{
                      fontFamily: FONTS.display,
                      fontWeight: 800,
                      fontSize: 38,
                      color: theme.text,
                      letterSpacing: "-0.02em",
                      lineHeight: 1.15,
                    }}
                  >
                    {txt}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    );
  }

  if (item.type === "callout_card") {
    return (
      <div style={stageContainer}>
        <div
          style={{
            ...bentoCard,
            padding: "46px 50px",
            width: "100%",
            display: "flex",
            flexDirection: "column",
            gap: 24,
            position: "relative",
            overflow: "hidden",
          }}
        >
          <div
            style={{
              position: "absolute",
              left: 0,
              top: 0,
              height: 6,
              width: `${Math.round(25 + progress * 75)}%`,
              background: theme.accent,
            }}
          />
          <div style={{ display: "flex", alignItems: "center", gap: 16 }}>
            <div
              style={{
                width: 54,
                height: 54,
                borderRadius: 16,
                background: `${theme.accent}22`,
                border: `1.5px solid ${theme.accent_border}`,
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
              }}
            >
              <SparkIcon color={theme.accent} size={28} />
            </div>
            {item.label ? (
              <span
                style={{
                  fontFamily: FONTS.mono,
                  fontSize: 23,
                  fontWeight: 700,
                  letterSpacing: "0.09em",
                  textTransform: "uppercase",
                  color: theme.accent,
                }}
              >
                {item.label}
              </span>
            ) : null}
          </div>
          <span
            style={{
              fontFamily: FONTS.display,
              fontWeight: 800,
              fontSize: 52,
              letterSpacing: "-0.025em",
              lineHeight: 1.14,
              color: theme.text,
            }}
          >
            {item.text || ""}
          </span>
        </div>
      </div>
    );
  }

  // Inline compact kinetic pills (`keyword_pop` & `stat_badge`)
  return (
    <div style={stageContainer}>
      <div
        style={{
          ...bentoCard,
          padding: "22px 42px",
          borderRadius: 999,
          display: "flex",
          alignItems: "center",
          gap: 20,
        }}
      >
        <div
          style={{
            width: 52,
            height: 52,
            borderRadius: 999,
            background: theme.accent,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            boxShadow: `0 0 22px ${theme.accent}66`,
          }}
        >
          <SparkIcon color={theme.accent_ink} size={26} />
        </div>
        <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
          {(item.subtext || item.label) ? (
            <span
              style={{
                fontFamily: FONTS.mono,
                fontWeight: 700,
                fontSize: 19,
                letterSpacing: "0.09em",
                textTransform: "uppercase",
                color: theme.muted,
              }}
            >
              {item.subtext || item.label}
            </span>
          ) : null}
          <span
            style={{
              fontFamily: FONTS.heading,
              fontWeight: 700,
              fontSize: 52,
              letterSpacing: "-0.03em",
              lineHeight: 1.05,
              color: theme.accent,
            }}
          >
            {item.text || ""}
          </span>
        </div>
      </div>
    </div>
  );
};
