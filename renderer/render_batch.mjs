// Single-bundle multi-clip 30fps Remotion renderer (cross-platform Mac + Windows).
// Bundles once with symlinked publicDir (`..`) and renders muted H.264 video for fast -14 LUFS muxing.
import { bundle } from "@remotion/bundler";
import { renderMedia, selectComposition } from "@remotion/renderer";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const manifestPath = process.argv[2];
if (!manifestPath) {
  console.error("Usage: node render_batch.mjs <batch_manifest.json>");
  process.exit(1);
}

const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
const concurrency = manifest.concurrency || 4;
const timings = {};

const tBundle0 = Date.now();
const pubDir = manifest.publicDir ? path.resolve(manifest.publicDir) : path.resolve(__dirname, "../runs");
const serveUrl = await bundle({
  entryPoint: path.resolve(__dirname, "src/index.tsx"),
  publicDir: pubDir,
  symlinkPublicDir: true,
  enableCaching: true,
});
timings._bundle_s = Number(((Date.now() - tBundle0) / 1000).toFixed(2));
console.log(`[renderer] Bundled once in ${timings._bundle_s}s`);

for (const job of manifest.jobs) {
  const t0 = Date.now();
  const inputProps = JSON.parse(fs.readFileSync(job.specPath, "utf8"));
  const dualSingleStream =
    !inputProps.framing?.multitrack &&
    (inputProps.framing?.shots ?? []).some((s) => s.mode === "screen_speaker");
  const jobConcurrency = dualSingleStream ? Math.min(concurrency, 4) : concurrency;
  const composition = await selectComposition({
    serveUrl,
    id: "ClipComp",
    inputProps,
    chromiumOptions: { gl: "angle" },
  });
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      await renderMedia({
        composition,
        serveUrl,
        codec: "h264",
        crf: 18,
        muted: true,
        outputLocation: job.outPath,
        inputProps,
        concurrency: attempt === 0 ? jobConcurrency : Math.max(2, Math.min(jobConcurrency, 3)),
        offthreadVideoThreads: 4,
        delayRenderTimeoutInMilliseconds: 90000,
        chromiumOptions: { gl: "angle" },
      });
      break;
    } catch (err) {
      if (attempt === 1) throw err;
      console.warn(`[renderer] Retrying ${job.id} after transient FFmpeg/temp error...`);
    }
  }
  const sec = Number(((Date.now() - t0) / 1000).toFixed(2));
  timings[job.id] = sec;
  console.log(`[renderer] ${job.id}: ${composition.durationInFrames} frames rendered in ${sec}s`);
}

console.log(`REMOTION_TIMING=${JSON.stringify(timings)}`);
