"""MIDI input listener.

This module provides:
- `list_inputs()` to list available MIDI input ports
- `MidiListener` that can listen from:
    1) a real-time MIDI port (mido.open_input)
    2) a MIDI file (background thread plays MIDIFile.play())

Compared to your 1.0 version, this file adds:
- `is_done()` so the GUI can optionally auto-quit when file playback ends.
"""

from __future__ import annotations

import queue
import threading
from typing import List, Optional

import mido


def list_inputs() -> List[str]:
    """Return available MIDI input port names."""
    return mido.get_input_names()


def list_outputs() -> List[str]:
    """Return available MIDI output port names."""
    return mido.get_output_names()


class MidiListener:
    """Unified MIDI event listener.

    Args:
        port_name: real-time MIDI input port name (exclusive with midi_file)
        midi_file: path to a .mid file to play back (exclusive with port_name)
    """

    def __init__(
        self,
        port_name: Optional[str] = None,
        midi_file: Optional[str] = None,
        midi_out_port: Optional[str] = None,
        sf2_soundfont: Optional[str] = None,
    ):
        if port_name and midi_file:
            raise ValueError("Use either port_name or midi_file, not both.")

        self._source = "port" if midi_file is None else "file"
        self._queue: "queue.Queue[mido.Message]" = queue.Queue()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._port: Optional[mido.ports.BaseInput] = None
        self._out: Optional[mido.ports.BaseOutput] = None
        self._fs = None

        if midi_out_port is not None:
            try:
                out_name = None if midi_out_port in ("", "default") else midi_out_port
                self._out = mido.open_output(out_name)
            except Exception as e:
                print(f"[MidiListener] WARNING: failed to open MIDI output '{midi_out_port}': {e}")
                self._out = None
        if sf2_soundfont is not None:
            try:
                import fluidsynth
                self._fs = fluidsynth.Synth()
                self._fs.start()
                sfid = self._fs.sfload(sf2_soundfont)
                for ch in range(16):
                    self._fs.program_select(ch, sfid, 0, 0)
            except Exception as e:
                print(f"[MidiListener] WARNING: failed to init FluidSynth with '{sf2_soundfont}': {e}")
                self._fs = None

        if midi_file:
            self._thread = threading.Thread(target=self._play_file, args=(midi_file,), daemon=True)
            self._thread.start()
        else:
            # If port_name is None, mido will open the system default port.
            self._port = mido.open_input(port_name)

    def _play_file(self, path: str) -> None:
        """Play a MIDI file in background, pushing non-meta events to the queue."""
        try:
            midi = mido.MidiFile(path)
            for msg in midi.play():
                if self._stop.is_set():
                    break
                if not msg.is_meta:
                    self._queue.put(msg)
                    self._send_out(msg)
        finally:
            self._stop.set()

    def poll(self) -> List[mido.Message]:
        """Fetch currently pending MIDI messages.

        - For port: returns all messages in the port's pending buffer.
        - For file: non-blocking drain of the internal queue.
        """
        if self._source == "port":
            assert self._port is not None
            messages = list(self._port.iter_pending())
            for msg in messages:
                self._send_out(msg)
            return messages

        messages: List[mido.Message] = []
        while True:
            try:
                messages.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return messages

    def is_done(self) -> bool:
        """Whether file playback has finished and no more events are pending.

        For real-time port sources, always returns False.
        """
        if self._source != "file":
            return False
        return self._stop.is_set() and self._queue.empty()

    def close(self) -> None:
        """Stop listening and close resources."""
        self._stop.set()
        if self._port is not None:
            self._port.close()
        if self._out is not None:
            self._out.close()
        if self._fs is not None:
            try:
                self._fs.delete()
            except Exception:
                pass

    def _send_out(self, msg: mido.Message) -> None:
        if msg.is_meta:
            return
        sent = False
        if self._out is not None:
            try:
                self._out.send(msg)
                sent = True
            except Exception:
                pass
        if self._fs is not None:
            try:
                ch = getattr(msg, "channel", 0) or 0
                if msg.type == "note_on" and msg.velocity > 0:
                    self._fs.noteon(int(ch), int(msg.note), int(msg.velocity))
                elif msg.type in ("note_off", "note_on"):
                    self._fs.noteoff(int(ch), int(msg.note))
                elif msg.type == "control_change":
                    self._fs.cc(int(ch), int(msg.control), int(msg.value))
                elif msg.type == "program_change":
                    pass
                elif msg.type == "pitchwheel":
                    val = getattr(msg, "pitch", 0)
                    self._fs.pitch_bend(int(ch), int(val))
            except Exception:
                pass


class OfflineMidiListener:
    """Reads MIDI file events based on manual time steps (offline rendering)."""

    def __init__(self, midi_file: str):
        self.mid = mido.MidiFile(midi_file)
        self.msg_iter = iter(self.mid)
        self.current_msg = next(self.msg_iter, None)
        # mido messages have 'time' as delta time in seconds
        self.time_until_next = self.current_msg.time if self.current_msg else 0
        self.done = False

    def poll(self, dt: float) -> List[mido.Message]:
        """Advance time by dt and return all messages occurring in this window."""
        messages = []
        if self.done:
            return messages

        elapsed = 0.0
        while elapsed < dt:
            step_remaining = dt - elapsed
            
            if self.time_until_next <= step_remaining:
                # Consume event
                elapsed += self.time_until_next
                if self.current_msg and not self.current_msg.is_meta:
                    messages.append(self.current_msg)
                
                # Setup next
                self.time_until_next = 0
                try:
                    self.current_msg = next(self.msg_iter)
                    self.time_until_next = self.current_msg.time
                except StopIteration:
                    self.done = True
                    self.current_msg = None
                    break
            else:
                # No more events in this step
                self.time_until_next -= step_remaining
                elapsed = dt

        return messages

    def is_done(self) -> bool:
        return self.done

    def close(self) -> None:
        pass
