"""Audio -> MIDI transcription + recording utilities (Waterfall AMT 2.0).

This module is designed to be "drop-in" for the `piano_transcription_inference`
model while being more robust across OSes (especially Windows), because the
upstream `PianoTranscription` will try to download weights via a `wget` shell
command.

Strategy used here:
- We download the pretrained checkpoint ourselves (pure Python, no `wget`).
- We pass the downloaded checkpoint_path into `PianoTranscription(...)`.
  Then the upstream code will NOT call `wget`.

Checkpoint source (as stated in the upstream README):
- Zenodo record 4034264

The checkpoint is ~165MB.
"""

from __future__ import annotations

import hashlib
import os
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union


ZENODO_URL = (
    "https://zenodo.org/record/4034264/files/"
    "CRNN_note_F1%3D0.9677_pedal_F1%3D0.9186.pth?download=1"
)
# The Zenodo page lists this MD5 for the file (good integrity check).
ZENODO_MD5 = "22b961b77c1878239fec963362097045"

# Upstream inference.py considers file valid if size >= 1.6e8 bytes.
MIN_CHECKPOINT_BYTES = int(1.6e8)


@dataclass
class RecordingConfig:
    """Microphone recording parameters."""

    duration_s: float
    sample_rate: int = 16000
    channels: int = 1
    device: Optional[Union[int, str]] = None


def _md5_of_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


from typing import Optional, Tuple, Union, Callable

def download_checkpoint(
    checkpoint_path: Union[str, Path],
    url: str = ZENODO_URL,
    min_bytes: int = MIN_CHECKPOINT_BYTES,
    md5: Optional[str] = ZENODO_MD5,
    force: bool = False,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Path:
    """Download the pretrained checkpoint if missing.

    Args:
        checkpoint_path: where to save the checkpoint.
        url: download URL.
        min_bytes: minimal byte size to consider the download valid.
        md5: expected md5 hash; if provided, we verify after download.
        force: re-download even if file already exists.
        progress_callback: function(downloaded_bytes, total_bytes) -> None
    
    Returns:
        Path to the checkpoint.
    """

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    if checkpoint_path.exists() and not force:
        size = checkpoint_path.stat().st_size
        if size >= min_bytes:
            # Optional md5 verify (only if user wants stricter verification).
            if md5:
                try:
                    got = _md5_of_file(checkpoint_path)
                    if got.lower() == md5.lower():
                        return checkpoint_path
                    print(
                        f"[Model] Checkpoint md5 mismatch. expected={md5} got={got}. Re-downloading..."
                    )
                except Exception:
                    # If hashing fails for any reason, just keep going.
                    return checkpoint_path
            else:
                return checkpoint_path

    tmp_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".part")
    
    # Resume support logic
    resume_header = {}
    file_mode = "wb"
    downloaded = 0
    
    if tmp_path.exists():
        # Check if we can resume
        existing_size = tmp_path.stat().st_size
        if existing_size > 0:
            print(f"[Model] Found partial download ({existing_size/1e6:.1f}MB). Attempting resume...")
            resume_header["Range"] = f"bytes={existing_size}-"
            file_mode = "ab"
            downloaded = existing_size

    print("[Model] Downloading pretrained weights (~165MB)...")
    print(f"[Model] From: {url}")
    print(f"[Model] To:   {checkpoint_path}")

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Waterfall-AMT/2.0)",
            **resume_header
        },
    )

    start = time.time()
    try:
        with urllib.request.urlopen(req) as resp, tmp_path.open(file_mode) as f:
            total = resp.headers.get("Content-Length")
            # If Content-Range is present, Content-Length is the chunk size, not total
            content_range = resp.headers.get("Content-Range")
            
            if content_range:
                # Content-Range: bytes 100-200/1000
                total_size_str = content_range.split('/')[-1]
                total_i = int(total_size_str) if total_size_str.isdigit() else None
            else:
                total_i = int(total) + downloaded if total is not None else None
                
            last_print = 0.0
            
            while True:
                chunk = resp.read(1024 * 1024)  # 1MB
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)

                now = time.time()
                # Report progress every 0.5s
                if now - last_print >= 0.5:
                    last_print = now
                    if total_i:
                        pct = downloaded / total_i * 100
                        print(f"[Model] {downloaded/1e6:.1f}MB / {total_i/1e6:.1f}MB ({pct:.1f}%)")
                        if progress_callback:
                            progress_callback(downloaded, total_i)
                    else:
                        print(f"[Model] {downloaded/1e6:.1f}MB")
                        if progress_callback:
                            progress_callback(downloaded, -1)
            
            # Final progress update
            if progress_callback:
                progress_callback(downloaded, total_i if total_i else -1)

        tmp_path.replace(checkpoint_path)

    except urllib.error.HTTPError as e:
        # If range request fails (e.g. 416 Range Not Satisfiable), retry without range
        if e.code == 416 and "Range" in resume_header:
             print("[Model] Resume failed (416). Retrying from scratch...")
             if tmp_path.exists():
                 tmp_path.unlink()
             return download_checkpoint(checkpoint_path, url, min_bytes, md5, force, progress_callback)
        raise e

    except Exception as e:
        raise RuntimeError(
            "Failed to download the pretrained model weights.\n"
            "If you're offline or behind a proxy, you can manually download the file from Zenodo:\n"
            "  - record: 4034264\n"
            "  - filename: CRNN_note_F1=0.9677_pedal_F1=0.9186.pth\n"
            "Then place it at the checkpoint_path shown above.\n"
        ) from e

    size = checkpoint_path.stat().st_size
    elapsed = time.time() - start
    print(f"[Model] Download finished: {size/1e6:.1f}MB in {elapsed:.1f}s")

    if size < min_bytes:
        raise RuntimeError(
            f"Downloaded checkpoint seems incomplete (size={size} bytes). Please retry."
        )

    if md5:
        got = _md5_of_file(checkpoint_path)
        if got.lower() != md5.lower():
            raise RuntimeError(
                f"Checkpoint md5 mismatch. expected={md5} got={got}. Try re-downloading."
            )

    return checkpoint_path


def record_microphone_to_wav(
    output_wav_path: Union[str, Path],
    cfg: RecordingConfig,
) -> Path:
    """Record from microphone and save to wav.

    Dependencies:
        pip install sounddevice soundfile

    Args:
        output_wav_path: where to write wav
        cfg: recording config

    Returns:
        Path to the written wav.
    """

    try:
        import sounddevice as sd  # type: ignore
        import soundfile as sf  # type: ignore
    except Exception as e:
        raise ImportError(
            "Recording requires 'sounddevice' and 'soundfile'.\n"
            "Install with: pip install sounddevice soundfile"
        ) from e

    out = Path(output_wav_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    frames = int(cfg.duration_s * cfg.sample_rate)
    if frames <= 0:
        raise ValueError("duration_s must be > 0")

    print(f"[Recorder] Recording {cfg.duration_s:.2f}s @ {cfg.sample_rate}Hz ...")
    audio = sd.rec(
        frames,
        samplerate=cfg.sample_rate,
        channels=cfg.channels,
        dtype="float32",
        device=cfg.device,
    )
    sd.wait()
    sf.write(str(out), audio, cfg.sample_rate)
    print(f"[Recorder] Saved: {out}")
    return out


def list_audio_devices() -> str:
    """Return a formatted string listing audio devices (for sounddevice)."""
    try:
        import sounddevice as sd  # type: ignore
    except Exception:
        return "sounddevice not installed. Run: pip install sounddevice"

    lines = []
    try:
        devices = sd.query_devices()
        default_in, default_out = sd.default.device
    except Exception as e:
        return f"Failed to query audio devices: {e}"

    lines.append("Index | InCh | OutCh | Default | Name")
    lines.append("------|------|-------|---------|-----")
    for i, d in enumerate(devices):
        is_def = ""
        if i == default_in:
            is_def += "IN"
        if i == default_out:
            is_def += "+OUT" if is_def else "OUT"
        lines.append(
            f"{i:>5} | {d.get('max_input_channels', 0):>4} | {d.get('max_output_channels', 0):>5} | {is_def:>7} | {d.get('name','')}")
    return "\n".join(lines)


def transcribe_audio_to_midi(
    audio_path: Union[str, Path],
    output_midi_path: Union[str, Path],
    device: str = "auto",
    checkpoint_path: Optional[Union[str, Path]] = None,
    save_debug_json: bool = True,
) -> Tuple[Path, dict]:
    """Transcribe an audio recording into a MIDI file.

    This uses the `piano_transcription_inference` package (PyTorch).

    Args:
        audio_path: input audio file path (wav/mp3/flac/...)
        output_midi_path: output MIDI path
        device: 'auto' | 'cpu' | 'cuda'
        checkpoint_path: if None, will use a default path under user's home.
                         We recommend passing a project-local path.
        save_debug_json: if True, also write `<midi_path>.json` with note events.

    Returns:
        (midi_path, transcribed_dict)
    """

    audio_path = Path(audio_path)
    output_midi_path = Path(output_midi_path)
    output_midi_path.parent.mkdir(parents=True, exist_ok=True)

    if device == "auto":
        try:
            import torch  # type: ignore

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"

    if device not in {"cpu", "cuda"}:
        raise ValueError("device must be one of: auto | cpu | cuda")

    try:
        import librosa  # type: ignore
    except Exception as e:
        raise ImportError("Missing dependency: librosa") from e

    try:
        from piano_transcription_inference import PianoTranscription, sample_rate  # type: ignore
    except Exception as e:
        raise ImportError(
            "Cannot import piano_transcription_inference.\n"
            "Make sure you've installed requirements: pip install -r requirements.txt"
        ) from e

    # Some users prefer keeping weights inside the project instead of HOME.
    # If checkpoint_path is provided, we ensure it exists and is valid.
    ckpt = None
    if checkpoint_path is not None:
        ckpt = download_checkpoint(checkpoint_path)

    print(f"[Transcriber] Loading audio: {audio_path}")
    audio, _ = librosa.load(path=str(audio_path), sr=sample_rate, mono=True)

    print(f"[Transcriber] Running model on {device} ...")
    transcriptor = PianoTranscription(device=device, checkpoint_path=str(ckpt) if ckpt else None)

    # [Tuning] Increase thresholds to reduce overtones/harmonics and false positives.
    # Defaults were onset=0.3, frame=0.1.
    # Higher onset_threshold prevents faint harmonics from being detected as notes.
    transcriptor.onset_threshold = 0.5
    transcriptor.frame_threshold = 0.3

    transcribed_dict = transcriptor.transcribe(audio, str(output_midi_path))

    if save_debug_json:
        try:
            import json

            debug_path = output_midi_path.with_suffix(output_midi_path.suffix + ".json")
            payload = {
                "est_note_events": transcribed_dict.get("est_note_events", []),
                "est_pedal_events": transcribed_dict.get("est_pedal_events", []),
            }
            debug_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[Transcriber] Wrote debug JSON: {debug_path}")
        except Exception:
            pass

    print(f"[Transcriber] Wrote MIDI: {output_midi_path}")
    return output_midi_path, transcribed_dict
