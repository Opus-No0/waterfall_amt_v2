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
import math
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union, List, Dict
import sys

# Ensure vendor libraries are importable
_CURRENT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _CURRENT_DIR.parent.parent
_VENDOR_PATH = _PROJECT_ROOT / "vendor" / "piano_transcription_inference"
if str(_VENDOR_PATH) not in sys.path:
    sys.path.insert(0, str(_VENDOR_PATH))


# Default to HF Mirror for speed in CN, fallback to original HF then Zenodo
MODEL_URLS = [
    # HF Mirror (Fastest for CN)
    "https://hf-mirror.com/spaces/nnethery/ByteDance-Piano-Transcription/resolve/main/CRNN_note_F1=0.9677_pedal_F1=0.9186.pth",
    # HF Original
    "https://huggingface.co/spaces/nnethery/ByteDance-Piano-Transcription/resolve/main/CRNN_note_F1=0.9677_pedal_F1=0.9186.pth",
    # Zenodo (Original, Slow)
    "https://zenodo.org/record/4034264/files/CRNN_note_F1%3D0.9677_pedal_F1%3D0.9186.pth?download=1"
]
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
    url: Union[str, List[str], None] = None,
    min_bytes: int = MIN_CHECKPOINT_BYTES,
    md5: Optional[str] = ZENODO_MD5,
    force: bool = False,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Path:
    """Download the pretrained checkpoint if missing.

    Args:
        checkpoint_path: where to save the checkpoint.
        url: download URL or list of URLs to try. If None, uses MODEL_URLS.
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

    # Determine URLs to try
    if url is None:
        target_urls = MODEL_URLS
    elif isinstance(url, str):
        target_urls = [url]
    else:
        target_urls = url

    last_error = None
    
    for i, current_url in enumerate(target_urls):
        try:
            return _download_from_url(
                current_url, checkpoint_path, min_bytes, md5, progress_callback
            )
        except Exception as e:
            last_error = e
            print(f"[Model] Download failed from {current_url}: {e}")
            if i < len(target_urls) - 1:
                print(f"[Model] Trying next mirror...")
                # Optional: slight delay before retry
                time.sleep(1)
            else:
                print(f"[Model] All mirrors failed.")

    if last_error:
        raise last_error
    return checkpoint_path


def _download_from_url(
    url: str,
    checkpoint_path: Path,
    min_bytes: int,
    md5: Optional[str],
    progress_callback: Optional[Callable[[int, int], None]]
) -> Path:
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

    print(f"[Model] Downloading pretrained weights (~165MB)...")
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
             # Recursive call to self (the inner helper)
             return _download_from_url(url, checkpoint_path, min_bytes, md5, progress_callback)
        raise e

    except Exception as e:
        # Let the outer loop handle generic errors (try next mirror)
        raise e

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


def _midi_note_to_hz(note: int) -> float:
    """Convert MIDI note number to frequency in Hz."""
    return 440.0 * (2.0 ** ((note - 69) / 12.0))


def _filter_harmonics(
    notes: List[Dict], 
    time_tol: float = 0.05, 
    freq_tol_cents: float = 50, 
    velocity_ratio: float = 0.6
) -> List[Dict]:
    """
    Remove likely harmonic overtones from the note list.
    
    Algorithm:
    1. Sort notes by pitch (low to high).
    2. For each note (potential fundamental), look for higher notes that start around the same time.
    3. Check if the higher note's frequency is close to an integer multiple (2f, 3f, 4f) of the lower note.
    4. If it is a harmonic AND its velocity is significantly lower, mark it for removal.
    
    Args:
        notes: List of dicts {'start_time', 'end_time', 'note', 'velocity'}
        time_tol: Tolerance in seconds for "simultaneous" start.
        freq_tol_cents: Tolerance in cents for harmonic frequency matching.
        velocity_ratio: If harmonic_velocity < fundamental_velocity * ratio, remove it.
    
    Returns:
        Filtered list of notes.
    """
    if not notes:
        return []

    # Sort by start time first to optimize window search, but we need nested loops.
    # Actually, let's just sort by pitch for the outer loop, but we need to find simultaneous notes.
    # Better approach: Group by time windows? No, brute force on active set is safer for now.
    # Given N is usually small (< few thousands), O(N^2) is acceptable for offline processing.
    
    # We'll use a set of indices to remove.
    to_remove = set()
    n_notes = len(notes)
    
    # Pre-calculate frequencies
    freqs = [_midi_note_to_hz(n['midi_note']) for n in notes]
    
    for i in range(n_notes):
        if i in to_remove:
            continue
            
        note_i = notes[i]
        f0 = freqs[i]
        t_start_i = note_i['onset_time']
        
        # Check against all other notes
        for j in range(n_notes):
            if i == j: 
                continue
            if j in to_remove:
                continue
                
            note_j = notes[j]
            f1 = freqs[j]
            t_start_j = note_j['onset_time']
            
            # 1. Must be higher pitch
            if f1 <= f0:
                continue
                
            # 2. Must start around same time (or note_j starts slightly later than note_i is okay too)
            # Harmonics usually appear simultaneously with attack.
            if abs(t_start_j - t_start_i) > time_tol:
                continue
                
            # 3. Check harmonic relationship
            # ratio f1/f0 should be close to integer (2, 3, 4...)
            ratio = f1 / f0
            nearest_harmonic = round(ratio)
            
            # We only care about 2nd, 3rd, 4th harmonics. Higher ones are rare or too weak.
            if nearest_harmonic < 2 or nearest_harmonic > 6:
                continue
                
            # Calculate deviation in cents: 1200 * log2(actual_ratio / integer_ratio)
            deviation_cents = abs(1200 * math.log2(ratio / nearest_harmonic))
            
            if deviation_cents < freq_tol_cents:
                # 4. Check velocity/loudness condition
                # Overtone should be weaker than fundamental
                if note_j['velocity'] < note_i['velocity'] * velocity_ratio:
                    to_remove.add(j)
                    # print(f"Removed harmonic: Note {note_j['midi_note']} (vel {note_j['velocity']}) is {nearest_harmonic}x of Note {note_i['midi_note']} (vel {note_i['velocity']})")

    return [n for k, n in enumerate(notes) if k not in to_remove]


def transcribe_audio_to_midi(
    audio_path: Union[str, Path],
    output_midi_path: Union[str, Path],
    device: str = "auto",
    checkpoint_path: Optional[Union[str, Path]] = None,
    save_debug_json: bool = True,
    onset_threshold: float = 0.5,
    frame_threshold: float = 0.3,
    min_note_duration: float = 0.02,
    enable_harmonic_filter: bool = False,
    remove_pedal: bool = False,
    progress_callback: Optional[Callable[[int, int], None]] = None,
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
        onset_threshold: Threshold for note onset detection (0.0-1.0). Higher = fewer false positives.
        frame_threshold: Threshold for frame activation (0.0-1.0). Higher = strictly stronger notes only.
        min_note_duration: Minimum duration (seconds) for a note to be kept.
        enable_harmonic_filter: If True, run post-processing to remove likely overtone/harmonic ghosts.
        remove_pedal: If True, discard all pedal (sustain) events from the output MIDI.
        progress_callback: function(current, total) -> None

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
        # Print the full traceback for debugging
        import traceback
        traceback.print_exc()
        raise ImportError(
            f"Cannot import piano_transcription_inference. Error: {e}\n"
            "Make sure you've installed requirements: pip install -r requirements.txt\n"
            "If using a virtual env, ensure it's activated."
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
    # Higher onset_threshold prevents faint harmonics from being detected as notes.
    print(f"[Transcriber] Tuning: onset={onset_threshold}, frame={frame_threshold}, min_dur={min_note_duration}s")
    transcriptor.onset_threshold = onset_threshold
    transcriptor.frame_threshold = frame_threshold
    transcriptor.min_note_duration = min_note_duration # Note: upstream might not have this, but let's check. 
    # Actually checking inference.py, it does NOT have min_note_duration. It's handled in post-proc here.

    transcribed_dict = transcriptor.transcribe(audio, str(output_midi_path), callback=progress_callback)

    # [Post-Processing] 1. Filter out short notes (noise)
    notes = transcribed_dict.get("est_note_events", [])
    
    # We will track if we modified the notes
    modified = False

    if min_note_duration > 0:
        original_count = len(notes)
        # notes structure: {'onset_time': float, 'offset_time': float, 'midi_note': int, 'velocity': int}
        notes = [
            n for n in notes 
            if (n['offset_time'] - n['onset_time']) >= min_note_duration
        ]
        if len(notes) != original_count:
            print(f"[Transcriber] Filtered {original_count - len(notes)} short notes (< {min_note_duration}s).")
            modified = True

    # [Post-Processing] 2. Harmonic/Overtone Suppression
    if enable_harmonic_filter:
        count_before_harm = len(notes)
        print("[Transcriber] Running Smart Harmonic Filter...")
        notes = _filter_harmonics(notes, velocity_ratio=0.6)
        if len(notes) != count_before_harm:
            print(f"[Transcriber] Harmonic Filter removed {count_before_harm - len(notes)} likely ghost overtones.")
            modified = True

    # If we modified anything, update the dict and re-write MIDI
    if modified:
        transcribed_dict["est_note_events"] = notes
        # We must re-write the MIDI file because transcriptor.transcribe wrote the raw one
        from vendor.piano_transcription_inference.piano_transcription_inference.utilities import write_events_to_midi
        
        pedal_events = transcribed_dict.get("est_pedal_events", [])
        if remove_pedal:
            pedal_events = []
            print("[Transcriber] Removed all pedal events.")

        write_events_to_midi(
            start_time=0,
            note_events=notes,
            pedal_events=pedal_events,
            midi_path=str(output_midi_path)
        )
        print(f"[Transcriber] Re-wrote filtered MIDI to: {output_midi_path}")
    elif remove_pedal:
        # If we didn't modify notes but requested remove_pedal, we still need to re-write
        from vendor.piano_transcription_inference.piano_transcription_inference.utilities import write_events_to_midi
        print("[Transcriber] Removed all pedal events.")
        write_events_to_midi(
            start_time=0,
            note_events=notes,
            pedal_events=[],
            midi_path=str(output_midi_path)
        )
        print(f"[Transcriber] Re-wrote MIDI (no pedal) to: {output_midi_path}")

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


def update_progress_proxy(progress_dict, task_id, current, total):
    """Helper to update progress in a shared dictionary (multiprocessing friendly)."""
    print(f"[Proxy] Updating progress for {task_id}: {current}/{total}")
    if progress_dict is not None:
        try:
            # Calculate percentage for easier consumption
            percent = 0
            if total > 0:
                percent = int((current / total) * 100)
            
            progress_dict[task_id] = {
                "current": current, 
                "total": total, 
                "percent": percent,
                "status": "processing"
            }
        except Exception as e:
            print(f"Failed to update progress: {e}")
    else:
        print(f"[Proxy] progress_dict is None for {task_id}")
