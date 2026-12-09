"""Cross-platform hardware & binary resolver (macOS + Windows + Linux)."""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HW_CACHE = ROOT / "engine" / "hardware.json"

_FFMPEG: str | None = None
_FFPROBE: str | None = None


def _add_common_paths() -> None:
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


def ensure_ffmpeg() -> tuple[str, str]:
    global _FFMPEG, _FFPROBE
    if _FFMPEG and _FFPROBE:
        return _FFMPEG, _FFPROBE
    _add_common_paths()
    ff = shutil.which("ffmpeg")
    fp = shutil.which("ffprobe")
    if not ff or not fp:
        import static_ffmpeg
        static_ffmpeg.add_paths()
        ff = shutil.which("ffmpeg")
        fp = shutil.which("ffprobe")
    if not ff or not fp:
        raise RuntimeError("FFmpeg/FFprobe could not be located even after static-ffmpeg initialization.")
    _FFMPEG, _FFPROBE = ff, fp
    return ff, fp


def ffmpeg_bin() -> str:
    return ensure_ffmpeg()[0]


def ffprobe_bin() -> str:
    return ensure_ffmpeg()[1]


def npx_bin() -> str:
    _add_common_paths()
    is_win = platform.system() == "Windows"
    npx = shutil.which("npx.cmd" if is_win else "npx") or shutil.which("npx")
    if not npx:
        raise RuntimeError("Node.js `npx` not found on PATH. Run `python setup.py` first.")
    return npx


def node_bin() -> str:
    _add_common_paths()
    node = shutil.which("node")
    if not node:
        raise RuntimeError("Node.js `node` not found on PATH. Run `python setup.py` first.")
    return node


def _test_encoder(ff: str, enc_args: list[str]) -> bool:
    try:
        res = subprocess.run(
            [ff, "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=320x320:d=0.1:r=30",
             "-frames:v", "2", *enc_args, "-f", "null", "-"],
            capture_output=True, timeout=8,
        )
        return res.returncode == 0
    except Exception:
        return False


def get_hardware(refresh: bool = False) -> dict:
    if HW_CACHE.exists() and not refresh:
        try:
            cached = json.loads(HW_CACHE.read_text(encoding="utf-8"))
            if (
                cached.get("os") == platform.system()
                and Path(str(cached.get("ffmpeg", ""))).exists()
                and Path(str(cached.get("ffprobe", ""))).exists()
            ):
                return cached
        except Exception:
            pass

    ff, fp = ensure_ffmpeg()
    sys_name = platform.system()
    arch = platform.machine().lower()
    cpus = os.cpu_count() or 4

    candidates: list[tuple[str, list[str]]] = []
    if sys_name == "Darwin":
        candidates.append(("h264_videotoolbox", ["-c:v", "h264_videotoolbox", "-b:v", "14M", "-allow_sw", "1", "-pix_fmt", "yuv420p"]))
    elif sys_name == "Windows":
        candidates.extend([
            ("h264_nvenc", ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "19", "-pix_fmt", "yuv420p"]),
            ("h264_qsv", ["-c:v", "h264_qsv", "-global_quality", "19", "-pix_fmt", "nv12"]),
            ("h264_amf", ["-c:v", "h264_amf", "-rc", "cqp", "-qp_i", "19", "-qp_p", "19", "-pix_fmt", "yuv420p"]),
        ])
    else:
        candidates.append(("h264_nvenc", ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "19", "-pix_fmt", "yuv420p"]))

    chosen_name = "libx264"
    chosen_args = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"]
    for name, args in candidates:
        if _test_encoder(ff, args):
            chosen_name, chosen_args = name, args
            break

    asr_backend = "faster_whisper_cpu"
    asr_model = "small"
    if sys_name == "Darwin" and arch in ("arm64", "aarch64"):
        try:
            import mlx_whisper  # noqa: F401
            asr_backend = "mlx_whisper"
            asr_model = "mlx-community/whisper-large-v3-turbo"
        except Exception:
            pass
    else:
        # Check if NVIDIA CUDA is usable by CTranslate2
        try:
            import ctranslate2
            if ctranslate2.get_cuda_device_count() > 0:
                asr_backend = "faster_whisper_cuda"
                asr_model = "distil-large-v3"
        except Exception:
            pass

    conc = min(8, max(2, cpus // 2))
    info = {
        "os": sys_name,
        "arch": arch,
        "cpus": cpus,
        "ffmpeg": ff,
        "ffprobe": fp,
        "video_encoder": chosen_name,
        "video_encoder_args": chosen_args,
        "asr_backend": asr_backend,
        "asr_model": asr_model,
        "remotion_concurrency": conc,
    }
    HW_CACHE.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info
