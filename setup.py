#!/usr/bin/env python3
"""One-command cross-platform installer for clipper-template (macOS + Windows + Linux).

Uses ONLY Python standard library so it runs cleanly before any virtualenv exists.
Installs/verifies `uv`, Python packages, FFmpeg, OpenCV YuNet face model, Node/Remotion,
local Whisper model cache, and hardware profile.
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)
YUNET_DST = ROOT / "engine" / "models" / "face_detection_yunet_2023mar.onnx"


def add_common_paths() -> None:
    home = Path.home()
    extra = [
        home / ".local" / "bin",
        home / ".cargo" / "bin",
        Path("/opt/homebrew/bin"),
        Path("/usr/local/bin"),
        home / "AppData" / "Local" / "Programs" / "nodejs",
        Path("C:/Program Files/nodejs"),
    ]
    cur = os.environ.get("PATH", "")
    parts = cur.split(os.pathsep)
    for p in extra:
        if p.exists() and str(p) not in parts:
            parts.insert(0, str(p))
    os.environ["PATH"] = os.pathsep.join(parts)


def step(msg: str) -> None:
    print(f"\n[setup] {msg}", flush=True)


def ensure_uv() -> str:
    add_common_paths()
    uv = shutil.which("uv")
    if uv:
        return uv
    step("Installing `uv` Python manager (user-space, no admin required)...")
    if platform.system() == "Windows":
        subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command",
             "irm https://astral.sh/uv/install.ps1 | iex"],
            check=True,
        )
    else:
        subprocess.run("curl -LsSf https://astral.sh/uv/install.sh | sh", shell=True, check=True)
    add_common_paths()
    uv = shutil.which("uv")
    if not uv:
        raise SystemExit("ERROR: `uv` installed but was not found on PATH. Restart Antigravity and run setup again.")
    return uv


def ensure_node() -> tuple[str, str]:
    add_common_paths()
    node = shutil.which("node")
    npm = shutil.which("npm.cmd" if platform.system() == "Windows" else "npm") or shutil.which("npm")
    if node and npm:
        return node, npm
    step("Node.js not found — attempting automatic install...")
    if platform.system() == "Windows" and shutil.which("winget"):
        subprocess.run(["winget", "install", "-e", "--id", "OpenJS.NodeJS.LTS", "--accept-source-agreements", "--accept-package-agreements"], check=False)
    elif platform.system() == "Darwin" and shutil.which("brew"):
        subprocess.run(["brew", "install", "node"], check=False)
    add_common_paths()
    node = shutil.which("node")
    npm = shutil.which("npm.cmd" if platform.system() == "Windows" else "npm") or shutil.which("npm")
    if not node or not npm:
        raise SystemExit(
            "ERROR: Node.js (v18+) is required for rendering animations.\n"
            "Download and install Node.js LTS from https://nodejs.org , reopen Antigravity, and say 'set this up' again."
        )
    return node, npm


def ensure_yunet() -> None:
    YUNET_DST.parent.mkdir(parents=True, exist_ok=True)
    if YUNET_DST.exists() and YUNET_DST.stat().st_size > 100_000:
        return
    step("Downloading lightweight YuNet face-tracking model (230 KB)...")
    req = urllib.request.Request(YUNET_URL, headers={"User-Agent": "Mozilla/5.0"})
    data = urllib.request.urlopen(req, timeout=30).read()
    YUNET_DST.write_bytes(data)


def pack_clean_template() -> Path:
    """Packs a clean, distributable `dist/clipper-template.zip` with zero local caches, runs, or machine files."""
    out_zip = ROOT / "dist" / "clipper-template.zip"
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    skip_dirs = {".git", ".venv", "node_modules", ".remotion", "__pycache__", "dist"}
    skip_files = {".DS_Store", "Thumbs.db", "hardware.json"}

    (ROOT / "runs").mkdir(parents=True, exist_ok=True)
    (ROOT / "runs" / ".gitkeep").write_text("")
    (ROOT / "music").mkdir(parents=True, exist_ok=True)
    (ROOT / "music" / ".gitkeep").write_text("")

    count = 0
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p in sorted(ROOT.rglob("*")):
            rel = p.relative_to(ROOT)
            parts = rel.parts
            if any(part in skip_dirs for part in parts):
                continue
            if p.is_dir():
                continue
            if p.name in skip_files or p.suffix in {".pyc", ".pyo"}:
                continue
            if parts[0] == "runs" and rel.as_posix() != "runs/.gitkeep":
                continue
            if parts[0] == "music" and rel.as_posix() != "music/.gitkeep":
                continue
            arcname = f"clipper-template/{rel.as_posix()}"
            zf.write(p, arcname=arcname)
            count += 1
    size_kb = out_zip.stat().st_size / 1024.0
    print(f"[pack] Packed {count} clean template files -> {out_zip} ({size_kb:.1f} KB)")
    return out_zip


def main() -> None:
    if "--pack" in sys.argv:
        pack_clean_template()
        return
    t0 = time.time()
    print("====================================================", flush=True)
    print("  AI Vertical Shorts Clipper — One-Command Setup", flush=True)
    print("====================================================", flush=True)
    (ROOT / "runs" / ".gitkeep").parent.mkdir(parents=True, exist_ok=True)
    (ROOT / "runs" / ".gitkeep").write_text("")
    (ROOT / "music" / ".gitkeep").parent.mkdir(parents=True, exist_ok=True)
    (ROOT / "music" / ".gitkeep").write_text("")

    uv = ensure_uv()
    node, npm = ensure_node()
    print(f"[setup] Found uv={uv}, node={node}", flush=True)

    step("Installing Python audio/video/transcription engine (`uv sync`)...")
    env = {**os.environ}
    env.pop("VIRTUAL_ENV", None)
    subprocess.run([uv, "sync", "--project", str(ROOT / "engine")], cwd=ROOT, env=env, check=True)

    ensure_yunet()

    step("Installing Remotion 30fps template renderer (`npm install`)...")
    subprocess.run([npm, "install", "--no-audit", "--no-fund"], cwd=ROOT / "renderer", env=env, check=True)

    npx = shutil.which("npx.cmd" if platform.system() == "Windows" else "npx") or shutil.which("npx")
    if npx:
        step("Ensuring headless browser for rendering...")
        subprocess.run([npx, "remotion", "browser", "ensure"], cwd=ROOT / "renderer", env=env, check=False)

    step("Benchmarking hardware, verifying FFmpeg, indexing CC0 sounds & warming local Whisper model...")
    subprocess.run(
        [uv, "run", "--project", str(ROOT / "engine"), "clipper", "doctor", "--warmup"],
        cwd=ROOT,
        env=env,
        check=True,
    )

    elapsed = time.time() - t0
    print("\n====================================================", flush=True)
    print(f"  SETUP COMPLETE in {elapsed:.1f}s! Ready to clip.", flush=True)
    print("  Try: /clip <path-to-video-or-youtube-url>", flush=True)
    print("====================================================", flush=True)


if __name__ == "__main__":
    main()
