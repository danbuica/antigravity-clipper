// Fast single-bundle multi-clip keyframe still renderer (`clipper preview`).
// Renders representative 540x960 JPEG stills across every shot in ~1.5-2.5s total.
import { bundle } from "@remotion/bundler";
import { openBrowser, renderStill, selectComposition } from "@remotion/renderer";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const manifestPath = process.argv[2];
if (!manifestPath) {
  console.error("Usage: node render_stills.mjs <preview_manifest.json>");
  process.exit(1);
}

const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
const t0 = Date.now();
const pubDir = manifest.publicDir ? path.resolve(manifest.publicDir) : path.resolve(__dirname, "../runs");
const serveUrl = await bundle({
  entryPoint: path.resolve(__dirname, "src/index.tsx"),
  publicDir: pubDir,
  symlinkPublicDir: true,
  enableCaching: true,
});

const browser = await openBrowser("chrome", {
  chromiumOptions: { gl: "angle" },
});

try {
  for (const job of manifest.jobs) {
    const inputProps = JSON.parse(fs.readFileSync(job.specPath, "utf8"));
    const composition = await selectComposition({
      serveUrl,
      id: "ClipComp",
      inputProps,
      puppeteerInstance: browser,
    });
    await Promise.all(
      job.frames.map((f) =>
        renderStill({
          composition,
          serveUrl,
          inputProps,
          frame: Math.max(0, Math.min(composition.durationInFrames - 1, f.frame)),
          imageFormat: "jpeg",
          jpegQuality: 88,
          scale: 0.5,
          output: f.outPath,
          puppeteerInstance: browser,
          offthreadVideoThreads: 2,
          delayRenderTimeoutInMilliseconds: 60000,
        }),
      ),
    );
  }
} finally {
  await browser.close({ silent: true });
}

const elapsed = Number(((Date.now() - t0) / 1000).toFixed(2));
console.log(`PREVIEW_TIMING_S=${elapsed}`);
