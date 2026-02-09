"""Waterfall MIDI visualizer (pygame).

This is based on your 1.0 waterfall renderer, with small adjustments:
- Import paths are local (no sys.path hacks)
- Exposed as a function: `run_visualizer(...)`
- Supports `note_offset` to fix any pitch mapping quirks
- Optional `auto_quit_on_end` when playing from a MIDI file
- Stronger visual mapping for velocity:
    * color already maps velocity
    * speed_multiplier slightly depends on velocity
    * particle count depends on velocity

The visualizer expects standard MIDI note_on/note_off messages with velocity.
"""

from __future__ import annotations

import colorsys
import sys
import math
import random
import os
import shutil
import subprocess
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import DefaultDict, Dict, List, Optional, Tuple

import pygame

from .midi_listener import MidiListener, OfflineMidiListener, list_inputs, list_outputs


# -----------------------------
# Visual constants
# -----------------------------

SCREEN_W = 1200
SCREEN_H = 720
FPS = 60

KEYBOARD_HEIGHT = 160
WATERFALL_HEIGHT = SCREEN_H - KEYBOARD_HEIGHT

NOTE_MIN = 21  # A0
NOTE_MAX = 108  # C8

WHITE_PCS = {0, 2, 4, 5, 7, 9, 11}
BLACK_PCS = {1, 3, 6, 8, 10}

BASE_SPEED = 220.0  # pixels per second
FLASH_DURATION = 0.18  # seconds
NOTE_ALPHA = 255


# -----------------------------
# Themes
# -----------------------------

def get_theme_color(velocity: int, note: int, theme_name: str = 'classic') -> Tuple[int, int, int]:
    """Map velocity (0..127) to color based on theme, with pitch-based hue shift."""
    ratio = max(0.0, min(1.0, velocity / 127.0))
    ratio = ratio**0.85

    stops = []
    if theme_name == 'fire':
        # Dark Red -> Red -> Orange -> Yellow -> White
        stops = [
            (0.0, (0, 0.9, 0.4)),    # Dark Red
            (0.4, (0, 0.9, 0.8)),    # Red
            (0.7, (30, 0.9, 1.0)),   # Orange
            (1.0, (60, 0.2, 1.0)),   # Yellow/White
        ]
    elif theme_name == 'ice':
        # Dark Blue -> Cyan -> White
        stops = [
            (0.0, (240, 0.9, 0.4)),  # Dark Blue
            (0.5, (190, 0.8, 0.9)),  # Cyan
            (1.0, (180, 0.1, 1.0)),  # White
        ]
    elif theme_name == 'nature':
        # Dark Green -> Green -> Lime -> Yellow
        stops = [
            (0.0, (120, 0.9, 0.3)),  # Dark Green
            (0.6, (100, 0.8, 0.8)),  # Green
            (1.0, (60, 0.6, 1.0)),   # Yellowish
        ]
    elif theme_name == 'pink':
        # Purple -> Pink -> White
        stops = [
            (0.0, (280, 0.9, 0.4)),
            (0.6, (320, 0.7, 0.9)),
            (1.0, (300, 0.1, 1.0)),
        ]
    else: # classic
        stops = [
            (0.0, (200.0, 0.75, 0.90)),
            (0.25, (185.0, 0.78, 0.92)),
            (0.5, (155.0, 0.80, 0.95)),
            (0.6, (95.0, 0.86, 0.98)),
            (1.0, (20.0, 0.92, 1.00)),
        ]

    final_h, final_s, final_v = 0.0, 0.0, 0.0
    found = False

    for i in range(len(stops) - 1):
        p0, c0 = stops[i]
        p1, c1 = stops[i + 1]
        if ratio <= p1:
            t = 0.0 if p1 == p0 else (ratio - p0) / (p1 - p0)
            final_h = c0[0] + (c1[0] - c0[0]) * t
            final_s = c0[1] + (c1[1] - c0[1]) * t
            final_v = c0[2] + (c1[2] - c0[2]) * t
            found = True
            break
            
    if not found:
        final_h, final_s, final_v = stops[-1][1]

    # Apply pitch-based hue shift
    # Shift hue slightly based on note pitch relative to Middle C (60)
    # Range A0(21) to C8(108) is about +/- 40 semitones
    # Shift: Low notes -> Lower Hue, High notes -> Higher Hue
    shift = (note - 60) * 0.8
    final_h = (final_h + shift) % 360.0

    r, g, b = colorsys.hsv_to_rgb(final_h / 360.0, final_s, final_v)
    return int(r * 255), int(g * 255), int(b * 255)


def adjust_color(color: Tuple[int, int, int], factor: float) -> Tuple[int, int, int]:
    """Adjust RGB brightness."""
    r, g, b = color
    return (
        max(0, min(255, int(r * factor))),
        max(0, min(255, int(g * factor))),
        max(0, min(255, int(b * factor))),
    )


def build_keyboard_layout(
    screen_w: int, keyboard_y: int, keyboard_height: int
) -> Dict[str, object]:
    """Build keyboard + lanes layout."""
    white_count = sum(1 for note in range(NOTE_MIN, NOTE_MAX + 1) if note % 12 in WHITE_PCS)
    white_w = screen_w / white_count
    black_w = white_w * 0.62
    black_h = keyboard_height * 0.62
    lane_w = white_w * 0.45

    white_keys: List[Tuple[int, pygame.Rect]] = []
    black_keys: List[Tuple[int, pygame.Rect]] = []
    white_rects: Dict[int, pygame.Rect] = {}
    black_rects: Dict[int, pygame.Rect] = {}
    note_to_lane: Dict[int, Tuple[float, float, bool]] = {}

    white_index = 0
    for note in range(NOTE_MIN, NOTE_MAX + 1):
        pc = note % 12
        if pc in WHITE_PCS:
            x = white_index * white_w
            rect = pygame.Rect(int(x), keyboard_y, int(white_w) + 1, keyboard_height)
            white_keys.append((note, rect))
            white_rects[note] = rect
            white_index += 1

    for note in range(NOTE_MIN, NOTE_MAX + 1):
        if note % 12 not in BLACK_PCS:
            continue
        prev_rect = white_rects.get(note - 1)
        next_rect = white_rects.get(note + 1)
        if not prev_rect or not next_rect:
            continue
        center_x = (prev_rect.centerx + next_rect.centerx) / 2
        x = center_x - black_w / 2
        rect = pygame.Rect(int(x), keyboard_y, int(black_w), int(black_h))
        black_keys.append((note, rect))
        black_rects[note] = rect

    for note in range(NOTE_MIN, NOTE_MAX + 1):
        rect = white_rects.get(note) or black_rects.get(note)
        if not rect:
            continue
        lane_x = rect.centerx - lane_w / 2
        note_to_lane[note] = (lane_x, lane_w, note % 12 in BLACK_PCS)

    return {
        "white_keys": white_keys,
        "black_keys": black_keys,
        "note_to_lane": note_to_lane,
        "white_w": white_w,
        "black_w": black_w,
        "black_h": black_h,
        "lane_w": lane_w,
    }


@dataclass
class VisualNote:
    note: int
    velocity: int
    x: float
    width: float
    color: Tuple[int, int, int]
    speed_multiplier: float
    y: float = float(WATERFALL_HEIGHT)
    height: float = 0.0
    active: bool = True

    def release(self) -> None:
        self.active = False

    def update(self, dt: float, base_speed: float) -> None:
        delta = base_speed * self.speed_multiplier * dt
        self.y -= delta
        if self.active:
            self.height += delta

    def alpha(self) -> int:
        return NOTE_ALPHA


@dataclass
class Particle:
    x: float
    y: float
    color: Tuple[int, int, int]
    vx: float
    vy: float
    max_life: float
    size: float
    life: float = 0.0


def emit_particles(
    particles: List[Particle], x: float, y: float, color: Tuple[int, int, int], count: int
) -> None:
    for _ in range(count):
        angle = random.uniform(-120, -60)
        speed = random.uniform(90, 180)
        rad = math.radians(angle)
        vx = speed * random.uniform(0.85, 1.1) * (math.cos(rad))
        vy = speed * random.uniform(0.85, 1.1) * (math.sin(rad))
        max_life = random.uniform(0.35, 0.6)
        size = random.uniform(1.6, 3.6)
        particles.append(Particle(x=x, y=y, color=color, vx=vx, vy=vy, max_life=max_life, size=size))


def update_particles(particles: List[Particle], dt: float) -> None:
    for p in list(particles):
        p.life += dt
        if p.life >= p.max_life:
            particles.remove(p)
            continue
        p.x += p.vx * dt
        p.y += p.vy * dt
        p.vy += 260 * dt


def draw_particles(screen: pygame.Surface, particles: List[Particle]) -> None:
    for p in particles:
        t = 1.0 - p.life / p.max_life
        alpha = int(200 * t)
        size = max(1, int(p.size * (0.6 + 0.6 * t)))
        surf = pygame.Surface((size * 2, size * 2), pygame.SRCALPHA)
        pygame.draw.circle(surf, (*p.color, alpha), (size, size), size)
        screen.blit(surf, (p.x - size, p.y - size))


def draw_gradient_note(screen: pygame.Surface, note: VisualNote, alpha: int) -> None:
    # Filter extremely short notes (visual noise/artifacts)
    if note.height < 4:
        return

    rect = pygame.Rect(int(note.x), int(note.y), int(note.width) + 1, int(note.height))
    if rect.top > WATERFALL_HEIGHT or rect.bottom < 0:
        return

    radius = max(3, int(min(rect.width, rect.height) * 0.18))
    surf = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)

    top_color = adjust_color(note.color, 1.12)
    mid_color = adjust_color(note.color, 0.98)
    bottom_color = adjust_color(note.color, 0.85)

    top_h = max(2, int(rect.height * 0.3))
    mid_h = max(2, int(rect.height * 0.4))
    bot_h = rect.height - top_h - mid_h

    pygame.draw.rect(surf, (*top_color, alpha), pygame.Rect(0, 0, rect.width, top_h), border_radius=radius)
    pygame.draw.rect(surf, (*mid_color, alpha), pygame.Rect(0, top_h, rect.width, mid_h))
    pygame.draw.rect(
        surf,
        (*bottom_color, alpha),
        pygame.Rect(0, top_h + mid_h, rect.width, bot_h),
        border_radius=radius,
    )

    gloss_h = max(2, min(25, int(rect.height * 0.18)))
    gloss_y_offset = max(1, min(10, int(rect.height * 0.06)))
    gloss_alpha = min(150, int(alpha * 0.40))  # Lower opacity to avoid "gray" look
    pygame.draw.rect(
        surf,
        (255, 255, 255, gloss_alpha),
        pygame.Rect(int(rect.width * 0.08), gloss_y_offset, int(rect.width * 0.84), gloss_h),
        border_radius=max(2, int(radius * 0.7)),
    )

    inner_color = (*adjust_color(note.color, 1.18), min(220, alpha))
    outer_color = (*adjust_color(note.color, 0.75), min(255, alpha))
    pygame.draw.rect(
        surf,
        inner_color,
        pygame.Rect(1, 1, rect.width - 2, rect.height - 2),
        width=1,
        border_radius=max(2, radius - 1),
    )
    pygame.draw.rect(surf, outer_color, pygame.Rect(0, 0, rect.width, rect.height), width=1, border_radius=radius)

    screen.blit(surf, rect.topleft)


def draw_background(screen: pygame.Surface) -> None:
    screen.fill((12, 14, 16))
    for y in range(0, WATERFALL_HEIGHT, 40):
        pygame.draw.line(screen, (24, 26, 30), (0, y), (SCREEN_W, y))


def draw_key_flash(screen: pygame.Surface, rect: pygame.Rect, color: Tuple[int, int, int], strength: float) -> None:
    radius = int(max(6, rect.width * (0.6 + 0.4 * strength)))
    surf = pygame.Surface((radius * 2, radius * 2), pygame.SRCALPHA)
    alpha = int(140 * strength)
    pygame.draw.circle(surf, (*color, alpha), (radius, radius), radius)
    screen.blit(surf, (rect.centerx - radius, rect.centery - radius))


def draw_keyboard(
    screen: pygame.Surface,
    layout: Dict[str, object],
    key_states: Dict[int, Tuple[int, int, int]],
    key_flashes: Dict[int, float],
    now: float,
) -> None:
    for note, rect in layout["white_keys"]:  # type: ignore[index]
        color = (245, 245, 245)
        if note in key_states:
            color = adjust_color(key_states[note], 1.1)
        pygame.draw.rect(screen, color, rect)
        pygame.draw.rect(screen, (40, 40, 40), rect, 1)

        flash_time = key_flashes.get(note)
        if flash_time is not None:
            strength = max(0.0, 1.0 - (now - flash_time) / FLASH_DURATION)
            if strength > 0:
                draw_key_flash(screen, rect, key_states.get(note, color), strength)

    for note, rect in layout["black_keys"]:  # type: ignore[index]
        color = (18, 18, 18)
        if note in key_states:
            color = adjust_color(key_states[note], 0.8)
        pygame.draw.rect(screen, color, rect)

        flash_time = key_flashes.get(note)
        if flash_time is not None:
            strength = max(0.0, 1.0 - (now - flash_time) / FLASH_DURATION)
            if strength > 0:
                draw_key_flash(screen, rect, key_states.get(note, color), strength)


def handle_midi_messages(
    messages,
    layout: Dict[str, object],
    visual_notes: List[VisualNote],
    active_notes: DefaultDict[int, List[VisualNote]],
    key_states: Dict[int, Tuple[int, int, int]],
    key_flashes: Dict[int, float],
    particles: List[Particle],
    now: float,
    note_offset: int,
    theme: str = 'classic',
    velocity_sensitivity: float = 1.0,
) -> None:
    """Convert MIDI messages to visual objects."""
    note_to_lane = layout["note_to_lane"]  # type: ignore[index]

    for msg in messages:
        if msg.type == "note_on" and msg.velocity > 0:
            display_note = msg.note + note_offset
            lane = note_to_lane.get(display_note)
            if lane is None:
                continue

            x, width, _ = lane
            
            # Apply velocity sensitivity
            raw_velocity = msg.velocity * velocity_sensitivity
            # Clamp to valid MIDI range (1-127) for visual logic
            effective_velocity = max(1, min(127, int(raw_velocity)))
            
            # Filter low velocity noise (often perceived as gray lines)
            # Use effective_velocity for filtering if sensitivity is low? 
            # Actually, let's filter based on the SCALED velocity so users can hide noise by lowering sensitivity
            if effective_velocity < 16:
                continue

            color = get_theme_color(effective_velocity, msg.note, theme)

            # velocity -> speed multiplier (subtle but noticeable)
            r = max(0.0, min(1.0, effective_velocity / 127.0))
            speed_multiplier = 0.90 + 0.35 * (r ** 0.6)

            visual = VisualNote(
                note=display_note,
                velocity=effective_velocity,
                x=float(x),
                width=float(width),
                color=color,
                speed_multiplier=speed_multiplier,
            )
            visual_notes.append(visual)
            active_notes[display_note].append(visual)
            key_states[display_note] = color
            key_flashes[display_note] = now

            lane_center = float(x) + float(width) * 0.5
            # More velocity -> more particles
            particle_count = int(8 + 22 * (r ** 0.7))
            emit_particles(particles, lane_center, WATERFALL_HEIGHT - 2, color, count=particle_count)

        elif msg.type in ("note_off", "note_on"):
            if msg.type == "note_on" and msg.velocity > 0:
                continue

            display_note = msg.note + note_offset
            if display_note not in active_notes or not active_notes[display_note]:
                continue
            visual = active_notes[display_note].pop()
            visual.release()

            if not active_notes[display_note]:
                active_notes.pop(display_note, None)
                key_states.pop(display_note, None)


def get_audio_sample_rate(file_path: str) -> int:
    """Get audio sample rate using soundfile (preferred) or ffprobe."""
    # Method 1: Try soundfile (most accurate if installed)
    try:
        import soundfile as sf
        info = sf.info(file_path)
        print(f"[Visualizer] Sample rate detected (soundfile): {info.samplerate}")
        return info.samplerate
    except Exception:
        pass

    # Method 2: Try ffprobe
    try:
        ffprobe_cmd = 'ffprobe'
        if shutil.which('ffprobe') is None:
            # Try to find in imageio_ffmpeg if available
            try:
                import imageio_ffmpeg
                # imageio_ffmpeg.get_ffmpeg_exe() gives ffmpeg, ffprobe is usually next to it
                ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
                possible_ffprobe = os.path.join(os.path.dirname(ffmpeg_exe), 'ffprobe.exe')
                if os.path.exists(possible_ffprobe):
                    ffprobe_cmd = possible_ffprobe
            except ImportError:
                pass

        if shutil.which(ffprobe_cmd) or os.path.exists(ffprobe_cmd):
            cmd = [
                ffprobe_cmd, 
                '-v', 'error', 
                '-select_streams', 'a:0', 
                '-show_entries', 'stream=sample_rate', 
                '-of', 'default=noprint_wrappers=1:nokey=1', 
                str(file_path)
            ]
            result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if result.returncode == 0:
                val = result.stdout.strip()
                if val.isdigit():
                    sr = int(val)
                    print(f"[Visualizer] Sample rate detected (ffprobe): {sr}")
                    return sr
    except Exception as e:
        print(f"[Visualizer] Error getting sample rate with ffprobe: {e}")
    
    print("[Visualizer] Warning: Could not detect sample rate. Assuming 44100Hz.")
    return 44100


def run_visualizer(
    midi_file: Optional[Path] = None,
    midi_port: Optional[str] = None,
    midi_out_port: Optional[str] = None,
    sf2_soundfont: Optional[str] = None,
    audio_file: Optional[Path] = None,
    note_offset: int = 0,
    auto_quit_on_end: bool = False,
    save_video: Optional[str] = None,
    theme: str = 'classic',
    speed: float = 1.0,
    min_duration: float = 0.0,
    velocity_sensitivity: float = 1.0,
) -> None:
    """Run the pygame visualizer.

    Args:
        midi_file: .mid file path to play.
        midi_port: MIDI input port name for realtime mode.
        midi_out_port: optional MIDI output port name to send events for sound.
        sf2_soundfont: Path to SoundFont file.
        audio_file: optional audio file to play alongside the MIDI visuals.
        note_offset: add this semitone offset to displayed note (debug/compat).
        auto_quit_on_end: if True and playing a MIDI file, auto-exit when file ends.
        save_video: optional path to export mp4 video (offline rendering).
        theme: Color theme name ('classic', 'fire', 'ice', 'nature', 'pink').
        speed: Scroll speed multiplier.
        min_duration: Minimum duration (seconds) to keep rendering even if MIDI ends.
        velocity_sensitivity: Multiplier for note velocity (brightness/particle count).
    """

    if midi_file is None and midi_port is None:
        raise ValueError("Provide either midi_file or midi_port")

    # Check ffmpeg availability if saving video
    ffmpeg_cmd = "ffmpeg"
    if save_video:
        # 1. Try explicit system path first (common in Docker/Linux)
        # This avoids using Conda's crippled ffmpeg which often lacks libx264
        if os.path.exists("/usr/bin/ffmpeg"):
            ffmpeg_cmd = "/usr/bin/ffmpeg"
        # 2. Fallback to PATH lookup
        elif not shutil.which(ffmpeg_cmd):
            # 3. Try imageio-ffmpeg as last resort
            try:
                import imageio_ffmpeg
                ffmpeg_cmd = imageio_ffmpeg.get_ffmpeg_exe()
            except ImportError:
                print("[Visualizer] Error: ffmpeg not found. Please install ffmpeg or imageio-ffmpeg.")
                return
        
        print(f"[Visualizer] Using ffmpeg binary: {ffmpeg_cmd}")

        if midi_file is None:
            print("[Visualizer] Error: Video export requires a MIDI file input (offline rendering).")
            return
        
        # Use dummy driver for offline rendering to avoid window creation
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        # Also set audio driver to dummy to avoid ALSA/soundcard errors in Docker
        os.environ["SDL_AUDIODRIVER"] = "dummy"

    pygame.init()
    screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
    pygame.display.set_caption("Waterfall AMT 2.0")
    clock = pygame.time.Clock()

    # Setup Listener
    if save_video:
        listener = OfflineMidiListener(str(midi_file))
        # Disable audio playback during rendering to avoid desync
        audio_to_play = None
        print(f"[Visualizer] Starting offline rendering to {save_video}...")
    else:
        listener = MidiListener(
            port_name=midi_port,
            midi_file=str(midi_file) if midi_file else None,
            midi_out_port=midi_out_port,
            sf2_soundfont=sf2_soundfont,
        )
        audio_to_play = audio_file

    layout = build_keyboard_layout(SCREEN_W, WATERFALL_HEIGHT, KEYBOARD_HEIGHT)

    visual_notes: List[VisualNote] = []
    particles: List[Particle] = []
    active_notes: DefaultDict[int, List[VisualNote]] = defaultdict(list)
    key_states: Dict[int, Tuple[int, int, int]] = {}
    key_flashes: Dict[int, float] = {}

    if audio_to_play is not None:
        try:
            pygame.mixer.init()
            pygame.mixer.music.load(str(audio_to_play))
            pygame.mixer.music.set_volume(0.9)
            pygame.mixer.music.play()
        except Exception as e:
            print(f"[Visualizer] WARNING: failed to play audio '{audio_to_play}': {e}")

    # Video Recorder Setup
    video_proc = None
    if save_video:
        # yuv420p is compatible with most players
        args = [
            ffmpeg_cmd, '-y',
            '-f', 'rawvideo',
            '-vcodec', 'rawvideo',
            '-s', f'{SCREEN_W}x{SCREEN_H}',
            '-pix_fmt', 'rgb24',
            '-r', str(FPS),
            '-i', '-',
            '-c:v', 'libx264',
            '-preset', 'fast',
            '-crf', '18',
            '-pix_fmt', 'yuv420p',
            save_video
        ]
        print(f"[Visualizer] FFmpeg command: {' '.join(args)}")
        try:
            video_proc = subprocess.Popen(args, stdin=subprocess.PIPE, stderr=sys.stderr)
        except Exception as e:
            print(f"[Visualizer] Error starting ffmpeg: {e}")
            return

    running = True
    accumulated_time = 0.0
    
    while running:
        if save_video:
            # Offline rendering: fixed time step
            dt = 1.0 / FPS
            accumulated_time += dt
            now = accumulated_time
            
            # Pump event loop
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
        else:
            dt = clock.tick(FPS) / 1000.0
            now = time.time()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

        if isinstance(listener, OfflineMidiListener):
            messages = listener.poll(dt)
        else:
            messages = listener.poll()

        handle_midi_messages(
            messages,
            layout,
            visual_notes,
            active_notes,
            key_states,
            key_flashes,
            particles,
            now,
            note_offset=note_offset,
            theme=theme,
            velocity_sensitivity=velocity_sensitivity,
        )

        # clear expired flashes
        for note, t in list(key_flashes.items()):
            if now - t > FLASH_DURATION:
                key_flashes.pop(note, None)

        # update notes
        for n in list(visual_notes):
            n.update(dt, BASE_SPEED * speed)
            if n.y + n.height < 0:
                visual_notes.remove(n)

        update_particles(particles, dt)

        # draw
        draw_background(screen)
        for n in visual_notes:
            alpha = n.alpha()
            if alpha > 0:
                draw_gradient_note(screen, n, alpha)

        draw_particles(screen, particles)
        draw_keyboard(screen, layout, key_states, key_flashes, now)
        
        if save_video and video_proc:
            try:
                pixels = pygame.image.tostring(screen, 'RGB')
                video_proc.stdin.write(pixels)
            except IOError as e:
                print(f"[Visualizer] ffmpeg stdin closed unexpectedly: {e}")
                running = False
            pygame.display.flip()
        else:
            pygame.display.flip()

        if (auto_quit_on_end or save_video) and listener.is_done() and not visual_notes:
            if accumulated_time >= min_duration:
                running = False

    listener.close()
    if pygame.mixer.get_init():
        pygame.mixer.music.stop()
        pygame.mixer.quit()
    pygame.quit()
    
    # Post-process: Merge Audio
    if save_video and video_proc:
        video_proc.stdin.close()
        video_proc.wait()
        
        if audio_file and os.path.exists(audio_file):
            print("[Visualizer] Merging audio...")
            temp_video = str(save_video) + ".temp.mp4"
            shutil.move(save_video, temp_video)
            
            merge_cmd = [
                ffmpeg_cmd, '-y',
                '-i', temp_video,
                '-i', str(audio_file),
                '-c:v', 'copy',
            ]

            if note_offset != 0:
                print(f"[Visualizer] Applying pitch shift: {note_offset} semitones")
                try:
                    sr = get_audio_sample_rate(str(audio_file))
                    # asetrate = sr * 2^(n/12)
                    # atempo = 1 / 2^(n/12)
                    # Calculate pitch shift factor for 12-TET (Twelve-Tone Equal Temperament)
                    # factor = 2 ^ (semitones / 12)
                    factor = 2 ** (note_offset / 12.0)
                    new_sr = int(sr * factor)
                    tempo_val = 1.0 / factor
                    
                    # atempo filter is limited to [0.5, 2.0]
                    # chain multiple atempo filters if needed
                    atempo_filters = []
                    
                    # Handle tempo > 2.0
                    while tempo_val > 2.0:
                        atempo_filters.append("atempo=2.0")
                        tempo_val /= 2.0
                        
                    # Handle tempo < 0.5
                    while tempo_val < 0.5:
                        atempo_filters.append("atempo=0.5")
                        tempo_val *= 2.0
                        
                    atempo_filters.append(f"atempo={tempo_val}")
                    
                    filter_str = f"asetrate={new_sr},{','.join(atempo_filters)}"
                    merge_cmd.extend(['-filter:a', filter_str])
                    
                    # Since we are re-encoding, aac is good
                    merge_cmd.extend(['-c:a', 'aac'])
                except Exception as e:
                    print(f"[Visualizer] Error creating pitch shift filter: {e}. Fallback to copy.")
                    merge_cmd.extend(['-c:a', 'aac'])
            else:
                merge_cmd.extend(['-c:a', 'aac'])

            merge_cmd.extend(['-shortest', str(save_video)])
            subprocess.run(merge_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            
            if os.path.exists(temp_video):
                os.remove(temp_video)
            print(f"[Visualizer] Export complete: {save_video}")
        else:
            print(f"[Visualizer] Export complete (no audio): {save_video}")


def list_midi_ports() -> List[str]:
    return list_inputs()


def list_midi_outputs() -> List[str]:
    return list_outputs()
