import mimetypes
import os
import shutil
import stat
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

    Uses the stream's duration field, or else the span of its packet
    timestamps (first packet start to last packet end). It never uses the
    container duration, which follows the longest track, nor Matroska's
    DURATION tag, which is the track's end time and so includes any start
    offset; either would make the timing correction stretch the video.
    """
    def probe(*args: str) -> str:
        command = ["ffprobe", "-v", "error", "-select_streams", "v:0", *args, target_path]
        try:
            return subprocess.check_output(command, encoding="utf-8").strip()
        except (subprocess.CalledProcessError, OSError, UnicodeDecodeError):
            return ""

    try:
        seconds = float(probe("-show_entries", "stream=duration", "-of", "csv=p=0"))
        if seconds > 0:
            return seconds
    except ValueError:
        pass

    packets = []
    for line in probe("-show_entries", "packet=pts_time,duration_time", "-of", "csv=p=0").splitlines():
        fields = line.split(",")
        try:
            pts = float(fields[0])
        except (ValueError, IndexError):
            continue
        try:
            length = float(fields[1])
        except (ValueError, IndexError):
            length = None
        packets.append((pts, length))
    if not packets:
        return 0.0
    starts = sorted(pts for pts, _ in packets)
    # Packets without a duration are assumed to last one typical frame.
    steps = [b - a for a, b in zip(starts, starts[1:]) if b > a]
    frame = sorted(steps)[len(steps) // 2] if steps else 0.0
    end = max(pts + (length if length else frame) for pts, length in packets)
    return max(0.0, end - starts[0])


def get_start_times(target_path: str):
    """Return (timeline start, video start) in seconds, as ffprobe reports them.

    FFmpeg shifts every stream of an input by the input's own start time
    (the container start_time), so copied audio keeps its offset relative to
    that. The processed video starts at 0 and has to be shifted by the
    source video's start relative to the same reference.
    """
    def probe(*args: str) -> float:
        command = ["ffprobe", "-v", "error", *args, "-of", "csv=p=0", target_path]
        try:
            return float(subprocess.check_output(command, encoding="utf-8").strip())
        except (subprocess.CalledProcessError, OSError, UnicodeDecodeError, ValueError):
            return 0.0

    timeline = probe("-show_entries", "format=start_time")
    video = probe("-select_streams", "v:0", "-show_entries", "stream=start_time")
    return timeline, video


def extract_frames(target_path: str, fps_str: str = None) -> bool:
    """Extract frames as a constant-frame-rate image sequence.

    The fps filter resamples variable-frame-rate sources to a constant rate,
    so the "%04d.png" sequence encoded later at that same rate keeps the
    original duration and stays in sync with the audio.

    Returns False without touching the folder if an entry that is not a
    regular file (a directory or a symbolic link) uses a frame's name:
    FFmpeg would fail on it, write through it or read it as an extra frame.
    """
    temp_directory_path = get_temp_directory_path(target_path)
    target_fps = fps_str if fps_str else get_processing_fps_ratio(target_path)
    blocked = get_frame_name_collisions(target_path)
    if blocked:
        names = ", ".join(sorted(os.path.basename(path) for path in blocked))
        print(f"Cannot extract frames into {temp_directory_path}: {names} "
              "has the name of a frame but is not a regular file. "
              "Move or rename it, then try again.")
        return False
    # A previous run (e.g. with keep_frames on) can leave more numbered PNGs
    # than this extraction writes; they would be picked up and encoded too.
    # get_temp_frame_paths only returns the generated sequence, so other
    # files in the folder are never removed.
    for stale_frame in get_temp_frame_paths(target_path):
        os.remove(stale_frame)
    return run_ffmpeg(
        [
            "-i", target_path,
            "-vf", f"fps={target_fps},format=rgb24",
            # Without this, a video track that starts after the audio is
            # padded with copies of its first frame back to time 0.
            "-vsync", "0",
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
    # start_number 1: without it the image2 reader starts at any 0000.png
    # left in the folder and adds it as an extra first frame.
    ffmpeg_args = [
        "-r", r_value,
        "-start_number", "1",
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
            "-start_number", "1",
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


# Audio codec to convert to when the source audio can't be copied into the
# output container as-is (e.g. pcm_mulaw into MP4).
_AUDIO_FALLBACK_CODECS = {".webm": "libopus", ".ogg": "libopus"}
_AUDIO_FALLBACK_DEFAULT = "aac"


def finalize_output(target_path: str, output_path: str) -> bool:
    """Write the final output with correct timing, adding the source audio if kept.

    - Timing: if the processed video's duration differs from the original
      video track's by more than 0.5%, its timestamps are rescaled with
      -itsscale (stream copy, no re-encode). If the original duration is
      unknown, no rescaling is done.
    - Start offset: the source audio keeps its own timestamps; the processed
      video, which starts at 0, is shifted to where the source video starts,
      so tracks that start at different times stay in sync.
    - Length: the output ends where the source video ends; longer audio is
      trimmed there and shorter audio simply ends early.
    - Audio: copied when possible, otherwise converted to a codec the output
      container accepts.

    Returns True when the output was written as requested. If the audio
    could not be added either way, the video is still written without it and
    False is returned so the caller can report the problem.
    """
    temp_output_path = get_temp_output_path(target_path)
    if not os.path.isfile(temp_output_path):
        return False

    orig_duration = get_video_duration(target_path)
    proc_duration = get_video_duration(temp_output_path)
    want_audio = bool(modules.globals.keep_audio)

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

    # The source audio is copied with its own timestamps, which already carry
    # any delay relative to the video; only the processed video, which starts
    # at 0, needs shifting to where the source video starts.
    timeline_start, video_start = get_start_times(target_path)
    video_offset = max(0.0, video_start - timeline_start)

    def build_args(audio_codec):
        # -itsscale / -itsoffset must come before the -i they apply to.
        args = []
        if pts_scale != 1.0:
            args += ["-itsscale", str(pts_scale)]
        if video_offset > 0:
            # FFmpeg applies -itsoffset before -itsscale, so pre-divide the
            # offset to land the video at video_offset after scaling.
            args += ["-itsoffset", str(video_offset / pts_scale)]
        args += ["-i", temp_output_path]
        if audio_codec:
            args += ["-i", target_path]
        args += ["-map", "0:v:0"]
        if audio_codec:
            # Trailing "?" makes the map optional, so a source without audio
            # (or one ffprobe couldn't read) never fails the mux.
            args += ["-map", "1:a:0?", "-c:a", audio_codec]
        args += ["-c:v", "copy"]
        if orig_duration > 0:
            args += ["-t", str(video_offset + orig_duration)]
        args += ["-y", output_path]
        return args

    if want_audio:
        extension = os.path.splitext(output_path)[1].lower()
        fallback = _AUDIO_FALLBACK_CODECS.get(extension, _AUDIO_FALLBACK_DEFAULT)
        for codec in ("copy", fallback):
            if run_ffmpeg(build_args(codec)):
                return True
        print(
            "[DLC] finalize_output: could not add the source audio to "
            f"{output_path}; writing the video without audio."
        )

    if run_ffmpeg(build_args(None)):
        return not want_audio
    move_temp(target_path, output_path)
    return False


def is_generated_frame(path: str) -> bool:
    """True for names the "%04d.png" frame sequence produces: 0001.png, 0002.png, ...

    FFmpeg numbers frames from 1 and pads to four digits, growing past 9999
    without extra padding (10000.png). Other PNGs that happen to sit in the
    temp folder, e.g. notes.png, 0000.png or 00001.png, are not frames. Only
    ASCII digits count (str.isdigit also accepts e.g. "²", which int()
    rejects). This only checks the name; the extension may be in any case.
    get_temp_frame_paths decides which entries really are frames.
    """
    stem, ext = os.path.splitext(os.path.basename(path))
    if ext.lower() != ".png" or not (stem.isascii() and stem.isdigit()):
        return False
    number = int(stem)
    return number >= 1 and stem == f"{number:04d}"


def _frame_named_entries(target_path: str) -> List[Any]:
    """(entry path, frame path FFmpeg uses for it) for entries named like a frame.

    Lists every entry rather than globbing "*.png", whose case sensitivity
    depends on the platform (on macOS it would miss "0002.PNG"). For
    "0002.PNG" the frame path is ".../0002.png": on a case-insensitive file
    system both names reach the same entry.
    """
    temp_directory_path = get_temp_directory_path(target_path)
    try:
        names = os.listdir(temp_directory_path)
    except OSError:
        return []
    entries = []
    for name in names:
        if is_generated_frame(name):
            path = os.path.join(temp_directory_path, name)
            entries.append((path, os.path.splitext(path)[0] + ".png"))
    return entries


def get_temp_frame_paths(target_path: str) -> List[str]:
    """Paths of the extracted frames, i.e. the generated "%04d.png" sequence only.

    Only regular files count; directories and symbolic links are never
    frames (symbolic links are not followed). A name with an uppercase
    extension counts only when it is the same file as the lowercase frame
    name, i.e. on a case-insensitive file system where FFmpeg wrote the
    frame into that existing file; on a case-sensitive one it is a separate
    file and not a frame.
    """
    frames = []
    for path, frame_path in _frame_named_entries(target_path):
        try:
            frame_stat = os.lstat(frame_path)
            entry_stat = frame_stat if path == frame_path else os.lstat(path)
        except OSError:
            continue
        if not stat.S_ISREG(frame_stat.st_mode):
            continue
        if (entry_stat.st_dev, entry_stat.st_ino) != (frame_stat.st_dev, frame_stat.st_ino):
            continue
        frames.append(path)
    return frames


def get_frame_name_collisions(target_path: str) -> List[str]:
    """Entries at a frame path that are not regular files: directories and
    symbolic links, dangling ones included. FFmpeg would fail on them, write
    through them or read them as frames, and they are not ours to delete.
    """
    collisions = []
    for path, frame_path in _frame_named_entries(target_path):
        try:
            frame_stat = os.lstat(frame_path)
        except OSError:
            continue  # case-sensitive file system: "0002.PNG" is not at the frame path
        if not stat.S_ISREG(frame_stat.st_mode):
            collisions.append(path)
    return collisions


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
