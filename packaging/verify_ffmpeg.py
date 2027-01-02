import os
import subprocess
import sys
from pathlib import Path


bundle = Path(sys.argv[1]).resolve()
executable = bundle / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
env = os.environ.copy()
if sys.platform.startswith("linux"):
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        part for part in (str(bundle), env.get("LD_LIBRARY_PATH", "")) if part
    )


def available(option):
    result = subprocess.run(
        [str(executable), "-hide_banner", option],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        timeout=15,
    )
    return result.stdout


checks = (
    ("-protocols", {"rtmp", "srt", "rtp", "udp", "tcp"}),
    ("-decoders", {"h264", "hevc"}),
    ("-demuxers", {"concat", "sdp", "flv", "mpegts"}),
    ("-encoders", {"ppm"}),
)
if os.name == "nt":
    checks += (
        ("-hwaccels", {"cuda"}),
        ("-filters", {"scale_cuda", "hwdownload"}),
    )
for option, expected in checks:
    missing = expected - set(available(option).split())
    if missing:
        raise SystemExit(f"FFmpeg {option}: fehlt: {', '.join(sorted(missing))}")
print("FFmpeg-Protokolle, Demuxer und Codecs geprüft")
