"""Waterfall AMT 2.0 - One command pipeline

Audio (file or microphone) -> Piano transcription -> MIDI -> Waterfall visualization

Usage examples:

1) Transcribe an existing audio file and show waterfall:
    python run.py --audio /path/to/piano.wav

2) Record 8 seconds from microphone, transcribe, and show waterfall:
    python run.py --record 8

3) Only export MIDI (no GUI):
    python run.py --audio /path/to/piano.wav --no-gui

4) List audio devices (to find your microphone index):
    python run.py --list-audio-devices

Notes:
- On first run, the pretrained model (~165MB) will be downloaded into ./models/
- If you use mp3 input, you may need ffmpeg installed.
- PyTorch must be installed separately if pip doesn't pull it in.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

# Make local package importable without installation
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "app"))

from app.waterfall_amt.transcriber import (  # noqa: E402
    RecordingConfig,
    download_checkpoint,
    list_audio_devices,
    transcribe_audio_to_midi,
    record_microphone_to_wav,
)
from app.waterfall_amt.visualizer import list_midi_outputs, run_visualizer  # noqa: E402


DEFAULT_CKPT_NAME = "note_F1=0.9677_pedal_F1=0.9186.pth"


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Waterfall AMT 2.0 (audio->MIDI->waterfall)")

    src = p.add_mutually_exclusive_group(required=False)
    src.add_argument("--audio", type=str, help="Input audio file (wav/mp3/flac/...)")
    src.add_argument("--record", type=float, help="Record from microphone for N seconds")
    src.add_argument("--midi", type=str, help="Open waterfall from existing MIDI file")

    p.add_argument(
        "--out-dir",
        type=str,
        default=str(PROJECT_ROOT / "outputs"),
        help="Output directory (default: ./outputs)",
    )
    p.add_argument(
        "--midi-name",
        type=str,
        default="transcribed.mid",
        help="Output MIDI filename (default: transcribed.mid)",
    )
    p.add_argument(
        "--keep-audio",
        action="store_true",
        help="Copy input audio into output folder for bookkeeping",
    )

    p.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Inference device (auto/cpu/cuda)",
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        default=str(PROJECT_ROOT / "models" / DEFAULT_CKPT_NAME),
        help="Checkpoint path (default: ./models/<ckpt>.pth)",
    )
    p.add_argument(
        "--force-download",
        action="store_true",
        help="Force re-download checkpoint even if exists",
    )

    p.add_argument(
        "--no-gui",
        action="store_true",
        help="Do not open waterfall GUI; only export MIDI",
    )
    p.add_argument(
        "--auto-quit",
        action="store_true",
        help="Auto close GUI when MIDI playback ends",
    )
    p.add_argument(
        "--note-offset",
        type=int,
        default=0,
        help="Add semitone offset to displayed note (debug/compat). Default 0.",
    )
    p.add_argument(
        "--play-audio",
        action="store_true",
        help="Play input audio alongside the waterfall (only for --audio/--record).",
    )
    p.add_argument(
        "--midi-out",
        type=str,
        default=None,
        help="Send MIDI events to an output port for sound. Use --list-midi-outputs to see options.",
    )
    p.add_argument(
        "--sf2",
        type=str,
        default=None,
        help="SoundFont file (.sf2/.sf3) for built-in synth audio output.",
    )
    p.add_argument(
        "--save-video",
        type=str,
        default=None,
        help="Export visualization to MP4 video file (e.g. output.mp4). Offline rendering.",
    )
    p.add_argument(
        "--theme",
        type=str,
        default="classic",
        choices=["classic", "fire", "ice", "nature", "pink"],
        help="Visualizer color theme",
    )
    p.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Visualizer scroll speed multiplier",
    )
    p.add_argument(
        "--input-audio",
        type=str,
        default=None,
        help="Audio file to merge with video (when using --midi input)",
    )

    p.add_argument(
        "--min-duration",
        type=float,
        default=0.0,
        help="Minimum duration in seconds for the visualization (useful if MIDI is shorter than Audio)",
    )

    p.add_argument(
        "--velocity-sensitivity",
        type=float,
        default=1.0,
        help="Multiplier for note velocity to adjust brightness/particle count (default 1.0)",
    )

    p.add_argument(
        "--record-sr",
        type=int,
        default=16000,
        help="Recording sample rate (default 16000)",
    )
    p.add_argument(
        "--record-device",
        type=str,
        default=None,
        help="Microphone device (index or name). Use --list-audio-devices to see options.",
    )
    p.add_argument(
        "--list-audio-devices",
        action="store_true",
        help="List audio devices and exit",
    )
    p.add_argument(
        "--list-midi-outputs",
        action="store_true",
        help="List MIDI output ports and exit",
    )

    return p


def main() -> int:
    args = build_argparser().parse_args()

    if args.list_audio_devices:
        print(list_audio_devices())
        return 0
    if args.list_midi_outputs:
        print("\n".join(list_midi_outputs()))
        return 0

    if not args.audio and not args.record and not args.midi:
        print("ERROR: You must provide either --audio <path> or --record <seconds>\n")
        build_argparser().print_help()
        return 2

    if args.midi:
        midi_path = Path(args.midi).expanduser().resolve()
        if not midi_path.exists():
            print(f"ERROR: MIDI file not found: {midi_path}")
            return 2
        try:
            run_visualizer(
                midi_file=midi_path,
                midi_port=None,
                midi_out_port=args.midi_out,
                sf2_soundfont=args.sf2,
                audio_file=args.input_audio,
                note_offset=int(args.note_offset),
                auto_quit_on_end=bool(args.auto_quit),
                save_video=args.save_video,
                theme=args.theme,
                speed=args.speed,
                min_duration=args.min_duration,
                velocity_sensitivity=args.velocity_sensitivity,
            )
        except Exception as e:
            print(f"ERROR: visualization failed: {e}")
            return 1
        return 0

    out_dir = Path(args.out_dir) / _timestamp()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Prepare audio
    if args.audio:
        audio_path = Path(args.audio).expanduser().resolve()
        if not audio_path.exists():
            print(f"ERROR: audio file not found: {audio_path}")
            return 2

        if args.keep_audio:
            copied = out_dir / audio_path.name
            shutil.copy2(audio_path, copied)
            audio_path = copied
    else:
        # record
        try:
            device = None
            if args.record_device is not None:
                # allow numeric index or string
                if args.record_device.isdigit():
                    device = int(args.record_device)
                else:
                    device = args.record_device

            cfg = RecordingConfig(
                duration_s=float(args.record),
                sample_rate=int(args.record_sr),
                channels=1,
                device=device,
            )
            audio_path = record_microphone_to_wav(out_dir / "recording.wav", cfg)
        except Exception as e:
            print(f"ERROR: recording failed: {e}")
            return 1

    # 2) Ensure checkpoint exists (download if missing)
    ckpt_path = Path(args.checkpoint).expanduser().resolve()
    try:
        download_checkpoint(ckpt_path, force=bool(args.force_download))
    except Exception as e:
        print(f"ERROR: failed to prepare checkpoint: {e}")
        return 1

    # 3) Transcribe
    midi_path = out_dir / args.midi_name
    try:
        transcribe_audio_to_midi(
            audio_path=audio_path,
            output_midi_path=midi_path,
            device=args.device,
            checkpoint_path=ckpt_path,
            save_debug_json=True,
        )
    except Exception as e:
        print(f"ERROR: transcription failed: {e}")
        return 1

    print("\n✅ Done.")
    print(f"Audio: {audio_path}")
    print(f"MIDI : {midi_path}")

    if args.min_duration > 0:
        print(f"Minimum visualization duration set to: {args.min_duration}s")

    # 4) Visualize
    if not args.no_gui or args.save_video:
        try:
            run_visualizer(
                midi_file=midi_path,
                midi_port=None,
                midi_out_port=args.midi_out,
                sf2_soundfont=args.sf2,
                audio_file=audio_path if (args.play_audio or args.save_video) else None,
                note_offset=int(args.note_offset),
                auto_quit_on_end=bool(args.auto_quit),
                save_video=args.save_video,
                theme=args.theme,
                speed=args.speed,
                min_duration=args.min_duration,
                velocity_sensitivity=args.velocity_sensitivity,
            )
        except Exception as e:
            print(f"ERROR: visualization failed: {e}")
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
