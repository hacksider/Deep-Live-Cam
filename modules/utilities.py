import glob
import mimetypes
import os
import shutil
import subprocess
import urllib
from pathlib import Path
from typing import List, Any
from tqdm import tqdm

import modules.globals
from modules.model_downloader import _ssl_context

TEMP_FILE = "temp.mp4"
TEMP_DIRECTORY = "temp"


def run_ffmpeg(args: List[str]) -> bool:
    """Run ffmpeg with hardware acceleration and optimized settings."""
    commands = [
        "ffmpeg",
        "-hide_banner",
        "-hwaccel", "auto",  # Auto-detect hardware acceleration
        "-hwaccel_output_format", "auto",  # Use hardware format when possible
        "-threads", str(modules.globals.execution_threads or 0),  # 0 = auto-detect optimal thread count
        "-loglevel", modules.globals.log_level,
    ]
    commands.extend(args)
    try:
        subprocess.check_output(commands, stderr=subprocess.STDOUT)
        return True
    except subprocess.CalledProcessError as error:
        output = error.output.decode(errors="ignore").strip()
        if output:
            print(output)
    except Exception as error:
        print(f"ffmpeg execution failed: {error}")
    return False


def detect_fps(target_path: str) -> float:
    # avg_frame_rate, not r_frame_rate: for variable-frame-rate sources (phone
    # and screen recordings) r_frame_rate is the container's declared maximum,
    # often 2x the real rate, which made the output play at double speed.
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=avg_frame_rate",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        target_path,
    ]
    try:
        output = subprocess.check_output(command, encoding="utf-8").strip().split("/")
        numerator, denominator = map(int, output)
        return numerator / denominator
    except (
        subprocess.CalledProcessError,
        OSError,
        UnicodeDecodeError,
        ValueError,
        ZeroDivisionError,
    ):
        pass
    return 30.0


def detect_fps_ratio(target_path: str) -> str:
    """Return the real frame rate as an exact fraction string, e.g. "30000/1001".

    Passed straight to ffmpeg so timestamps use the exact rate instead of a
    rounded float, which drifts on long videos.
    """
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=avg_frame_rate",
        "-of", "default=noprint_wrappers=1:nokey=1",
        target_path,
    ]
    try:
        ratio = subprocess.check_output(command, encoding="utf-8").strip()
        numerator, denominator = map(int, ratio.split("/"))
        if numerator > 0 and denominator > 0:
            return f"{numerator}/{denominator}"
    except (subprocess.CalledProcessError, OSError, UnicodeDecodeError, ValueError):
        pass
    return "30/1"


def get_processing_fps_ratio(target_path: str) -> str:
    """Frame rate every extraction and encode for this run must share.

    The source's real rate when keep_fps is on, otherwise 30 fps. The face-map
    scan and the main run both extract through this, so the numbered frames
    they produce refer to the same moments in the video.
    """
    if modules.globals.keep_fps:
        return detect_fps_ratio(target_path)
    return "30/1"


def get_video_duration(target_path: str) -> float:
    """Return the video track's duration in seconds, or 0.0 if unknown.

    Uses the video stream's own duration rather than the container's, which
    follows whichever track is longest (often the audio). Falls back to the
    container duration for formats that don't store a per-stream duration.
    """
    for entries, stream in (("stream=duration", ["-select_streams", "v:0"]),
                            ("format=duration", [])):
        command = ["ffprobe", "-v", "error", *stream,
                   "-show_entries", entries, "-of", "csv=p=0", target_path]
        try:
            value = float(subprocess.check_output(command, encoding="utf-8").strip())
            if value > 0:
                return value
        except (subprocess.CalledProcessError, OSError, UnicodeDecodeError, ValueError):
            continue
    return 0.0


def has_audio_stream(target_path: str) -> bool:
    command = [
        "ffprobe", "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "stream=codec_type",
        "-of", "csv=p=0",
        target_path,
    ]
    try:
        return bool(subprocess.check_output(command, encoding="utf-8").strip())
    except (subprocess.CalledProcessError, OSError, UnicodeDecodeError):
        return False


def extract_frames(target_path: str, fps_str: str = None) -> None:
    """Extract frames as a constant-frame-rate image sequence.

    The fps filter resamples variable-frame-rate sources to a constant rate,
    so the "%04d.png" sequence encoded later at that same rate keeps the
    original duration and stays in sync with the audio.
    """
    temp_directory_path = get_temp_directory_path(target_path)
    target_fps = fps_str if fps_str else get_processing_fps_ratio(target_path)
    run_ffmpeg(
        [
            "-i", target_path,
            "-vf", f"fps={target_fps},format=rgb24",
            os.path.join(temp_directory_path, "%04d.png"),
        ]
    )


def create_video(target_path: str, fps: float = 30.0, fps_str: str = None) -> bool:
    """Create video with hardware-accelerated encoding and optimized settings."""
    temp_output_path = get_temp_output_path(target_path)
    temp_directory_path = get_temp_directory_path(target_path)
    
    # Determine optimal encoder based on available hardware
    encoder = modules.globals.video_encoder
    encoder_options = []
    
    # GPU-accelerated encoding options
    if 'CUDAExecutionProvider' in modules.globals.execution_providers:
        # NVIDIA GPU encoding
        if encoder == 'libx264':
            encoder = 'h264_nvenc'
            encoder_options = [
                "-preset", "p7",  # Highest quality preset for NVENC
                "-tune", "hq",  # High quality tuning
                "-rc", "vbr",  # Variable bitrate
                "-cq", str(modules.globals.video_quality),  # Quality level
                "-b:v", "0",  # Let CQ control bitrate
                "-multipass", "fullres",  # Two-pass encoding for better quality
            ]
        elif encoder == 'libx265':
            encoder = 'hevc_nvenc'
            encoder_options = [
                "-preset", "p7",
                "-tune", "hq",
                "-rc", "vbr",
                "-cq", str(modules.globals.video_quality),
                "-b:v", "0",
            ]
    elif 'DmlExecutionProvider' in modules.globals.execution_providers:
        # AMD/Intel GPU encoding (DirectML on Windows)
        if encoder == 'libx264':
            # Try AMD AMF encoder
            encoder = 'h264_amf'
            encoder_options = [
                "-quality", "quality",  # Quality mode
                "-rc", "vbr_latency",
                "-qp_i", str(modules.globals.video_quality),
                "-qp_p", str(modules.globals.video_quality),
            ]
        elif encoder == 'libx265':
            encoder = 'hevc_amf'
            encoder_options = [
                "-quality", "quality",
                "-rc", "vbr_latency",
                "-qp_i", str(modules.globals.video_quality),
                "-qp_p", str(modules.globals.video_quality),
            ]
    else:
        # CPU encoding with optimized settings
        if encoder == 'libx264':
            encoder_options = [
                "-preset", "medium",  # Balance speed/quality
                "-crf", str(modules.globals.video_quality),
                "-tune", "film",  # Optimize for film content
            ]
        elif encoder == 'libx265':
            encoder_options = [
                "-preset", "medium",
                "-crf", str(modules.globals.video_quality),
                "-x265-params", "log-level=error",
            ]
        elif encoder == 'libvpx-vp9':
            encoder_options = [
                "-crf", str(modules.globals.video_quality),
                "-b:v", "0",  # Constant quality mode
                "-cpu-used", "2",  # Speed vs quality (0-5, lower=slower/better)
            ]
    
    r_value = fps_str if fps_str else str(fps)

    # Build ffmpeg command
    ffmpeg_args = [
        "-r", r_value,
        "-i", os.path.join(temp_directory_path, "%04d.png"),
        "-c:v", encoder,
    ]
    
    # Add encoder-specific options
    ffmpeg_args.extend(encoder_options)
    
    # Add common options
    ffmpeg_args.extend([
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",  # Enable fast start for web playback
        "-vf", "colorspace=bt709:iall=bt601-6-625:fast=1",
        "-y",
        temp_output_path,
    ])
    
    # Try with hardware encoder first, fallback to software if it fails
    success = run_ffmpeg(ffmpeg_args)
    
    if not success and encoder in ['h264_nvenc', 'hevc_nvenc', 'h264_amf', 'hevc_amf']:
        # Fallback to software encoding
        print(f"Hardware encoding with {encoder} failed, falling back to software encoding...")
        fallback_encoder = 'libx264' if 'h264' in encoder else 'libx265'
        ffmpeg_args_fallback = [
            "-r", r_value,
            "-i", os.path.join(temp_directory_path, "%04d.png"),
            "-c:v", fallback_encoder,
            "-preset", "medium",
            "-crf", str(modules.globals.video_quality),
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-vf", "colorspace=bt709:iall=bt601-6-625:fast=1",
            "-y",
            temp_output_path,
        ]
        success = run_ffmpeg(ffmpeg_args_fallback)
    return success and os.path.isfile(temp_output_path)


def restore_audio(target_path: str, output_path: str) -> None:
    """Kept for compatibility; finalize_output also corrects timing."""
    finalize_output(target_path, output_path)


def finalize_output(target_path: str, output_path: str) -> None:
    """Write the final output with correct timing, muxing audio if wanted.

    Durations are the video tracks' own, so a longer or shorter audio track
    can't skew the correction. If the processed video's duration differs from
    the original's by more than 0.5%, its timestamps are rescaled with
    -itsscale (stream copy, no re-encode) so it plays at the original speed.
    The output is capped at the original video duration: longer audio is
    trimmed to it, shorter audio just ends early and never cuts the video.
    """
    temp_output_path = get_temp_output_path(target_path)
    if not os.path.isfile(temp_output_path):
        return

    orig_duration = get_video_duration(target_path)
    proc_duration = get_video_duration(temp_output_path)
    use_audio = modules.globals.keep_audio and has_audio_stream(target_path)

    pts_scale = 1.0
    if orig_duration > 0 and proc_duration > 0:
        ratio = orig_duration / proc_duration
        if abs(ratio - 1.0) > 0.005:
            pts_scale = ratio
            print(
                f"[DLC] finalize_output: duration mismatch "
                f"(processed={proc_duration:.3f}s original={orig_duration:.3f}s), "
                f"rescaling timestamps by {pts_scale:.6f}"
            )

    # -itsscale must come before the -i it applies to.
    args = []
    if pts_scale != 1.0:
        args += ["-itsscale", str(pts_scale)]
    args += ["-i", temp_output_path]
    if use_audio:
        args += ["-i", target_path]
    args += ["-map", "0:v:0"]
    if use_audio:
        args += ["-map", "1:a:0"]
    args += ["-c:v", "copy"]
    if use_audio:
        args += ["-c:a", "copy"]
    if orig_duration > 0:
        args += ["-t", str(orig_duration)]
    args += ["-avoid_negative_ts", "make_zero", "-y", output_path]

    if not run_ffmpeg(args):
        move_temp(target_path, output_path)


def get_temp_frame_paths(target_path: str) -> List[str]:
    temp_directory_path = get_temp_directory_path(target_path)
    return glob.glob((os.path.join(glob.escape(temp_directory_path), "*.png")))


def get_temp_directory_path(target_path: str) -> str:
    target_name, _ = os.path.splitext(os.path.basename(target_path))
    target_directory_path = os.path.dirname(target_path)
    return os.path.join(target_directory_path, TEMP_DIRECTORY, target_name)


def get_temp_output_path(target_path: str) -> str:
    temp_directory_path = get_temp_directory_path(target_path)
    return os.path.join(temp_directory_path, TEMP_FILE)


def normalize_output_path(source_path: str, target_path: str, output_path: str) -> Any:
    if source_path and target_path:
        source_name, _ = os.path.splitext(os.path.basename(source_path))
        target_name, target_extension = os.path.splitext(os.path.basename(target_path))
        if os.path.isdir(output_path):
            return os.path.join(
                output_path, source_name + "-" + target_name + target_extension
            )
    return output_path


def create_temp(target_path: str) -> None:
    temp_directory_path = get_temp_directory_path(target_path)
    Path(temp_directory_path).mkdir(parents=True, exist_ok=True)


def move_temp(target_path: str, output_path: str) -> None:
    temp_output_path = get_temp_output_path(target_path)
    if os.path.isfile(temp_output_path):
        if os.path.isfile(output_path):
            os.remove(output_path)
        shutil.move(temp_output_path, output_path)


def clean_temp(target_path: str) -> None:
    temp_directory_path = get_temp_directory_path(target_path)
    parent_directory_path = os.path.dirname(temp_directory_path)
    if not modules.globals.keep_frames and os.path.isdir(temp_directory_path):
        shutil.rmtree(temp_directory_path)
    if os.path.exists(parent_directory_path) and not os.listdir(parent_directory_path):
        os.rmdir(parent_directory_path)


def has_image_extension(image_path: str) -> bool:
    # splitext so only the real extension counts (e.g. "photo.png.bak" is not
    # an image); the set is centralized in globals to stay in sync with dialogs.
    return os.path.splitext(image_path)[1].lower() in modules.globals.IMAGE_EXTENSIONS


def is_image(image_path: str) -> bool:
    if image_path and os.path.isfile(image_path):
        # Extension check first — Windows mimetypes doesn't always register webp
        if has_image_extension(image_path):
            return True
        mimetype, _ = mimetypes.guess_type(image_path)
        return bool(mimetype and mimetype.startswith("image/"))
    return False


def is_video(video_path: str) -> bool:
    if video_path and os.path.isfile(video_path):
        mimetype, _ = mimetypes.guess_type(video_path)
        return bool(mimetype and mimetype.startswith("video/"))
    return False


def conditional_download(download_directory_path: str, urls: List[str]) -> None:
    if not os.path.exists(download_directory_path):
        os.makedirs(download_directory_path)
    for url in urls:
        download_file_path = os.path.join(
            download_directory_path, os.path.basename(url)
        )
        if not os.path.exists(download_file_path):
            request = urllib.request.Request(url)

            # Verified TLS on every platform; never disable verification here —
            # model files are executed by the ONNX runtime (#1890).
            response = urllib.request.urlopen(request, context=_ssl_context())
            total = int(response.headers.get("Content-Length", 0))
            with tqdm(
                total=total,
                desc="Downloading",
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
            ) as progress:
                with open(download_file_path, "wb") as f:
                    while True:
                        buffer = response.read(8192)
                        if not buffer:
                            break
                        f.write(buffer)
                        progress.update(len(buffer))


def resolve_relative_path(path: str) -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), path))


def get_video_dimensions(target_path: str) -> tuple:
    """Get video width and height using ffprobe."""
    command = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "csv=p=0:s=x",
        target_path,
    ]
    output = subprocess.check_output(command).decode().strip()
    width, height = map(int, output.split("x"))
    return width, height


def estimate_frame_count(target_path: str, fps: float = None) -> int:
    """Estimate total frame count from video duration and fps."""
    if fps is None:
        fps = detect_fps(target_path)
    command = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "csv=p=0",
        target_path,
    ]
    try:
        output = subprocess.check_output(command).decode().strip()
        duration = float(output)
        return int(duration * fps)
    except Exception:
        return 0
