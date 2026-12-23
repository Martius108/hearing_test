import tkinter as tk
from tkinter import ttk
import numpy as np
import sounddevice as sd
import threading
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import yaml
import math
import re
import sys
import subprocess
import os

# Fixed audio parameters
SAMPLERATE = 48000
FREQUENCIES = [100, 250, 500, 750, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000]
CHANNELS = ["left", "right"]
CONFIG_PATH = "/home/pi/camilladsp/configs/hifiberry.yml"
LOSS_THRESHOLD_DB = -40.0
MIRROR_SCALE = 0.6
MAX_REF_MIRROR_DB = 9.0
LANG_PATH = os.path.expanduser("~/.hoertest_lang")

# All texts shown in the windows
TEXTS = {
    "en": {
        "title": "Hearing Test with Auto Correction", "channel": "Channel:", "language": "Language:",
        "left": "Left", "right": "Right", "heard": "✔ Audible",
        "audio_error": "Audio error: {msg}", "audio_error_in": "Audio error ({context}): {msg}",
        "no_device": "No suitable output device found. Please check ALSA/PipeWire.",
        "playing": "{freq} Hz playing ({channel})", "stopped": "Tone stopped",
        "saved": "✔ {freq} Hz saved for {channel} at {db:.1f} dB",
        "frequency": "Frequency (Hz)", "threshold": "Hearing threshold (dB)", "profile": "Hearing profile",
        "loss_zone": "Hearing loss zone", "expected": "Expected range",
        "ref_left": "Use left as reference", "ref_right": "Use right as reference",
        "original": "{side} (original)", "corrected": "{side} (corrected)",
        "compare_title": "Thresholds: original vs. corrected (reference: {side})",
        "base_boost": "Base boost (broadband)", "fine": "Fine correction", "total": "Total correction",
        "gains_title": "Filter gains (applied to: {side})",
    },
    "de": {
        "title": "Hörtest für Autokorrektur", "channel": "Kanal:", "language": "Sprache:",
        "left": "Links", "right": "Rechts", "heard": "✔ Hörbar",
        "audio_error": "Audiofehler: {msg}", "audio_error_in": "Audiofehler ({context}): {msg}",
        "no_device": "Kein passendes Ausgabegerät gefunden. Bitte ALSA/PipeWire prüfen.",
        "playing": "{freq} Hz läuft ({channel})", "stopped": "Ton gestoppt",
        "saved": "✔ {freq} Hz gespeichert für {channel} bei {db:.1f} dB",
        "frequency": "Frequenz (Hz)", "threshold": "Hörschwelle (dB)", "profile": "Hörprofil",
        "loss_zone": "Hörverlust-Zone", "expected": "Erwarteter Bereich",
        "ref_left": "Links als Referenz", "ref_right": "Rechts als Referenz",
        "original": "{side} (original)", "corrected": "{side} (korrigiert)",
        "compare_title": "Schwellen: Original vs. Korrektur (Referenz: {side})",
        "base_boost": "Grundanhebung (Breitband)", "fine": "Feinkorrektur", "total": "Gesamtkorrektur",
        "gains_title": "Filter-Gains (angewendet: {side})",
    },
}


def load_language(path=LANG_PATH):
    """Return the saved UI language, English if nothing valid is stored."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            lang = f.read().strip()
    except OSError:
        return "en"
    return lang if lang in TEXTS else "en"


def read_camilla_playback_device_token(config_path=CONFIG_PATH):
    """Return playback device token like 'hw:2,0' from CamillaDSP config."""
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        playback = (((cfg.get("devices") or {}).get("playback")) or {})
        dev = str(playback.get("device", "")).strip()
        return dev if dev else None
    except Exception:
        return None


def _normalize_alsa_hw_token(token):
    """Normalize variations like 'hw:2,0' or 'hw=2.0' to canonical 'hw:2,0'."""
    if token is None:
        return None
    s = str(token).strip().lower()
    m = re.search(r"hw\s*[:=]\s*(\d+)\s*[,.]\s*(\d+)", s)
    if m:
        return f"hw:{m.group(1)},{m.group(2)}"
    return s


def resolve_device_ref_for_portaudio(device_ref):
    """Map ALSA token refs to a PortAudio device index when needed."""
    if isinstance(device_ref, int):
        return device_ref

    ref_norm = _normalize_alsa_hw_token(device_ref)
    if not ref_norm:
        return device_ref

    try:
        devices = sd.query_devices()
    except Exception:
        return device_ref

    # First pass: direct token containment in visible PortAudio device name.
    for idx, dev in enumerate(devices):
        name_l = str(dev.get("name", "")).lower()
        if ref_norm in name_l:
            return idx

    # Second pass: tolerate minor formatting differences (e.g. hw=2.0 vs hw:2,0).
    nums = re.findall(r"\d+", ref_norm)
    if len(nums) >= 2:
        needle = f"{nums[0]},{nums[1]}"
        for idx, dev in enumerate(devices):
            name_l = str(dev.get("name", "")).lower()
            if "hw" in name_l and needle in name_l:
                return idx

    return device_ref


def resolve_output_device(preferred_hints=None, preferred_device_token=None):
    """Resolve a usable output device even if ALSA names changed after updates."""
    hints = preferred_hints or [
        "hifiberry",
        "snd_rpi_hifiberry",
        "dacplusadc",
        "dacplusac",
        "audio hat",
    ]
    hints = [h.lower() for h in hints]

    devices = sd.query_devices()
    output_devices = [
        (idx, dev)
        for idx, dev in enumerate(devices)
        if int(dev.get("max_output_channels", 0)) > 0
    ]

    if not output_devices:
        raise RuntimeError("No audio output device found.")

    if preferred_device_token:
        token_l = preferred_device_token.lower()
        for idx, dev in output_devices:
            name_l = str(dev.get("name", "")).lower()
            if token_l in name_l:
                return idx, str(dev.get("name", idx))

    scored = []
    for idx, dev in output_devices:
        name_l = str(dev.get("name", "")).lower()
        score = sum(1 for h in hints if h in name_l)
        scored.append((score, int(dev.get("max_output_channels", 0)), idx, dev))

    scored.sort(reverse=True)
    best_score, _, best_idx, best_dev = scored[0]

    if best_score > 0:
        return best_idx, str(best_dev.get("name", best_idx))

    # sd.default.device is a _DefaultDevice object, not a real list/tuple -
    # direct subscript access to index 1 (output side) is more reliable.
    default_out = None
    try:
        default_out = sd.default.device[1]
    except Exception:
        pass

    for idx, dev in output_devices:
        if idx == default_out:
            return idx, str(dev.get("name", idx))

    # Explicitly prefer "default" or "pulse" over HDMI
    for prefer in ("default", "pulse"):
        for idx, dev in output_devices:
            if str(dev.get("name", "")).lower().startswith(prefer):
                return idx, str(dev.get("name", idx))

    idx, dev = output_devices[0]
    return idx, str(dev.get("name", idx))


def resolve_output_stream_settings(output_device_idx, preferred_samplerate=SAMPLERATE):
    """Resolve stream settings with strict priority to preserve prior working behavior."""
    dev = sd.query_devices(output_device_idx)
    max_out = int(dev.get("max_output_channels", 0))
    if max_out < 2:
        raise RuntimeError("Output device has fewer than 2 channels; the hearing test needs stereo.")

    dev_rate = int(dev.get("default_samplerate", 0) or 0)
    candidates = [
        # 1) Original target setup (as before in the code): 48k, stereo, float32
        (2, preferred_samplerate, "float32"),
        # 2) Common HAT/CamillaDSP path: S32_LE
        (2, preferred_samplerate, "int32"),
        # 3) Fall back on sample format only, keep the signal path otherwise
        (2, preferred_samplerate, "int16"),
    ]

    # 4) Only if the device explicitly reports a different default rate
    if dev_rate > 0 and dev_rate != preferred_samplerate:
        candidates.append((2, dev_rate, "float32"))
        candidates.append((2, dev_rate, "int32"))
        candidates.append((2, dev_rate, "int16"))

    errors = []
    for ch, rate, dtype in candidates:
        try:
            sd.check_output_settings(
                device=output_device_idx,
                channels=ch,
                samplerate=rate,
                dtype=dtype,
            )
            return {
                "channels": ch,
                "samplerate": rate,
                "dtype": dtype,
            }
        except Exception as e:
            errors.append(f"{ch}ch/{rate}Hz/{dtype}: {e}")

    details = " | ".join(errors) if errors else "no details"
    raise RuntimeError(
        "No compatible stereo stream found; please check the CamillaDSP/ALSA routing "
        f"({details})."
    )


def resolve_output_stream_settings_for_refs(device_refs, preferred_samplerate=SAMPLERATE):
    """Try stream settings against multiple device refs (e.g. 'hw:2,0' first, then index)."""
    if not device_refs:
        raise RuntimeError("No device reference to check.")

    all_errors = []
    for dev_ref in device_refs:
        try:
            pa_ref = resolve_device_ref_for_portaudio(dev_ref)
            print(f"Checking device ref: original={dev_ref} -> portaudio={pa_ref}")
            cfg = resolve_output_stream_settings(pa_ref, preferred_samplerate=preferred_samplerate)
            cfg["device_ref"] = pa_ref
            return cfg
        except Exception as e:
            all_errors.append(f"device={dev_ref}: {e}")

    raise RuntimeError(" | ".join(all_errors))


def encode_for_stream(data, dtype):
    """Convert float signal in [-1, 1] to the stream's target dtype."""
    clipped = np.clip(data, -1.0, 1.0)
    if dtype == "float32":
        return clipped.astype(np.float32)
    if dtype == "int16":
        return (clipped * 32767.0).astype(np.int16)
    if dtype == "int32":
        return (clipped * 2147483647.0).astype(np.int32)
    return clipped.astype(np.float32)


def _extract_portaudio_code(exc):
    """Try to read the numeric PortAudio error code (e.g. -9994)."""
    for arg in getattr(exc, "args", ()):
        if isinstance(arg, int):
            return arg
    m = re.search(r"(-\d{4,5})", str(exc))
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            return None
    return None


def format_audio_error(context, exc, device_name="", stream_cfg=None):
    """Build a readable diagnostic message with concrete next checks."""
    pa_code = _extract_portaudio_code(exc)
    cfg_txt = ""
    if stream_cfg:
        cfg_txt = (
            f" | cfg={stream_cfg.get('channels')}ch/{stream_cfg.get('samplerate')}Hz/"
            f"{stream_cfg.get('dtype')}"
        )
    dev_txt = f" | device={device_name}" if device_name else ""

    header = f"[{context}] {type(exc).__name__}: {exc}{dev_txt}{cfg_txt}"
    hint = ""

    if pa_code == -9994:
        hint = (
            "Hint: sample format not supported. "
            "Check the CamillaDSP rate/format against stream config and ALSA device."
        )
    elif pa_code == -9997:
        hint = "Hint: invalid/unsupported sample rate. Check for 48000 Hz along the whole chain."
    elif pa_code == -9998:
        hint = "Hint: invalid/unavailable device. Check that the expected HAT device is active."
    elif pa_code == -9985:
        hint = "Hint: device unavailable. Check whether another process is using it."
    elif pa_code is not None:
        hint = f"Hint: PortAudio code {pa_code}."

    if hint:
        return f"{header} | {hint}"
    return header


def log_audio_environment():
    """Print deterministic diagnostics about runtime path, backend and visible devices."""
    print("=== Audio Runtime Diagnostics ===")
    print(f"Python executable: {sys.executable}")
    print(f"sounddevice version: {getattr(sd, '__version__', 'unknown')}")

    try:
        pa = sd.get_portaudio_version()
        print(f"PortAudio version: {pa}")
    except Exception as e:
        print(f"PortAudio version: unknown ({e})")

    try:
        hostapis = sd.query_hostapis()
        default_hostapi = sd.default.hostapi
        print(f"Default hostapi index: {default_hostapi}")
        if isinstance(default_hostapi, int) and 0 <= default_hostapi < len(hostapis):
            print(f"Default hostapi name: {hostapis[default_hostapi].get('name')}")
    except Exception as e:
        print(f"HostAPI query failed: {e}")

    try:
        devices = sd.query_devices()
        print("Visible output devices (PortAudio):")
        found_out = False
        for idx, dev in enumerate(devices):
            out_ch = int(dev.get("max_output_channels", 0))
            if out_ch > 0:
                found_out = True
                hostapi_idx = int(dev.get("hostapi", -1))
                sr = dev.get("default_samplerate", "?")
                name = dev.get("name", "?")
                print(f"  #{idx}: {name} | out={out_ch} | sr={sr} | hostapi={hostapi_idx}")
        if not found_out:
            print("  (no output devices visible)")
    except Exception as e:
        print(f"Device query failed: {e}")
    print("=== End Audio Runtime Diagnostics ===")

class HoertestApp:
    def __init__(self, master):
        self.master = master
        self.lang = tk.StringVar(value=load_language())
        self.i18n_widgets = []  # (widget, text key), relabelled on language change
        self.status = None

        self.gain_values = {}
        self.start_buttons = {}
        self.tone_thread = None
        self.playing_freq = None
        self.stop_event = threading.Event()
        self.selected_channel = tk.StringVar(value="left")
        self.results = {ch: {} for ch in CHANNELS}
        self.output_device_idx = None
        self.output_device_name = ""
        self.output_device_ref = None
        self.audio_setup_error = None
        self.stream_channels = 2
        self.stream_samplerate = SAMPLERATE
        self.stream_dtype = "float32"
        self.camilladsp_was_active = False
        self.camilladsp_auto_stopped = False
        self.camilladsp_note = ""

        self.init_audio()

        self.build_ui()
        self.apply_language()
        if self.audio_setup_error:
            self.set_status("audio_error", "red", msg=self.audio_setup_error)
        else:
            self.status_label.config(
                text=(
                    f"Audio: {self.output_device_name} "
                    f"({self.stream_channels}ch/{self.stream_samplerate}Hz/{self.stream_dtype})"
                )
            )
        if self.camilladsp_note:
            print(self.camilladsp_note)

    def tr(self, key, **values):
        return TEXTS[self.lang.get()][key].format(**values)

    def set_status(self, key, color="blue", **values):
        self.status = (key, color, values)
        if "channel" in values:
            values = {**values, "channel": self.tr(values["channel"])}
        self.status_label.config(text=self.tr(key, **values), foreground=color)

    def apply_language(self):
        self.master.title(self.tr("title"))
        for widget, key in self.i18n_widgets:
            widget.config(text=self.tr(key))
        if self.status:
            key, color, values = self.status
            self.set_status(key, color, **values)

    def change_language(self):
        self.apply_language()
        try:
            with open(LANG_PATH, "w", encoding="utf-8") as f:
                f.write(self.lang.get())
        except OSError as exc:
            print(f"Could not save the language: {exc}")

    def _camilla_run(self, *args):
        return subprocess.run(
            ["sudo", "-n", "systemctl", *args, "camilladsp"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )

    def ensure_camilladsp_stopped(self):
        try:
            state = self._camilla_run("is-active")
        except Exception as exc:
            self.camilladsp_note = f"CamillaDSP check failed: {exc}"
            return

        if state.returncode == 0 and state.stdout.strip() == "active":
            self.camilladsp_was_active = True
            try:
                stop_res = self._camilla_run("stop")
            except Exception as exc:
                self.camilladsp_note = f"CamillaDSP could not be stopped: {exc}"
                return

            if stop_res.returncode == 0:
                self.camilladsp_auto_stopped = True
                self.camilladsp_note = "CamillaDSP stopped automatically for the hearing test."
            else:
                detail = (stop_res.stderr or stop_res.stdout).strip()
                self.camilladsp_note = (
                    "CamillaDSP is still running. If you hear no sound, stop it manually "
                    f"before the test. Detail: {detail or 'sudo without password not allowed'}"
                )
        elif state.returncode not in (0, 3):
            detail = (state.stderr or state.stdout).strip()
            self.camilladsp_note = f"CamillaDSP state unclear: {detail}"

    def restore_camilladsp(self):
        if not self.camilladsp_auto_stopped:
            return
        try:
            start_res = self._camilla_run("start")
            if start_res.returncode != 0:
                detail = (start_res.stderr or start_res.stdout).strip()
                print(f"CamillaDSP could not be restarted automatically: {detail}")
        except Exception as exc:
            print(f"CamillaDSP could not be restarted automatically: {exc}")

    def get_stream_cfg(self):
        return {
            "channels": self.stream_channels,
            "samplerate": self.stream_samplerate,
            "dtype": self.stream_dtype,
            "device_ref": self.output_device_ref,
        }

    def show_audio_error(self, context, exc):
        msg = format_audio_error(
            context=context,
            exc=exc,
            device_name=self.output_device_name,
            stream_cfg=self.get_stream_cfg(),
        )
        print(msg)
        self.set_status("audio_error_in", "red", context=context, msg=exc)

    def init_audio(self):
        try:
            self.ensure_camilladsp_stopped()
            log_audio_environment()

            preferred_token = read_camilla_playback_device_token(CONFIG_PATH)
            if preferred_token:
                print(f"CamillaDSP playback device from YAML: {preferred_token}")

            self.output_device_idx, self.output_device_name = resolve_output_device(
                preferred_device_token=preferred_token
            )
            device_refs = []
            if preferred_token:
                device_refs.append(preferred_token)
            device_refs.append(self.output_device_idx)

            stream_cfg = resolve_output_stream_settings_for_refs(
                device_refs,
                preferred_samplerate=SAMPLERATE,
            )
            self.stream_channels = stream_cfg["channels"]
            self.stream_samplerate = stream_cfg["samplerate"]
            self.stream_dtype = stream_cfg["dtype"]
            self.output_device_ref = stream_cfg.get("device_ref", self.output_device_idx)
            print(f"Selected audio output device: #{self.output_device_idx} - {self.output_device_name}")
            print(
                "Stream configuration used: "
                f"{self.stream_channels}ch, {self.stream_samplerate} Hz, {self.stream_dtype}, "
                f"device_ref={self.output_device_ref}"
            )
        except Exception as e:
            self.audio_setup_error = format_audio_error(
                context="audio-init",
                exc=e,
                device_name=self.output_device_name,
                stream_cfg=self.get_stream_cfg(),
            )
            print(f"Audio initialisation failed: {self.audio_setup_error}")

    # ---- UI ----
    def build_ui(self):
        channel_label = ttk.Label(self.master)
        channel_label.grid(row=0, column=0, sticky="w", padx=6)
        self.i18n_widgets.append((channel_label, "channel"))
        for i, ch in enumerate(CHANNELS):
            radio = ttk.Radiobutton(self.master, variable=self.selected_channel, value=ch)
            radio.grid(row=0, column=i + 1, sticky="w", padx=6)
            self.i18n_widgets.append((radio, ch))

        language_label = ttk.Label(self.master)
        language_label.grid(row=0, column=3, sticky="e", padx=6)
        self.i18n_widgets.append((language_label, "language"))
        for i, lang in enumerate(("de", "en")):
            ttk.Radiobutton(
                self.master, text=lang.upper(), variable=self.lang, value=lang, command=self.change_language
            ).grid(row=0, column=4 + i, sticky="w", padx=6)

        for idx, freq in enumerate(FREQUENCIES):
            row = 1 + (idx // 6) * 4
            col = idx % 6

            ttk.Label(self.master, text=f"{freq} Hz").grid(row=row, column=col)
            scale = ttk.Scale(self.master, from_=-15, to=-93, orient="vertical", length=250)
            scale.set(-60)
            scale.grid(row=row + 1, column=col, padx=5, sticky="ns")
            self.gain_values[freq] = scale

            btn = ttk.Button(self.master, text="▶ Start", command=lambda f=freq: self.toggle_tone(f))
            btn.grid(row=row + 2, column=col, pady=2, sticky="ew")
            self.start_buttons[freq] = btn


            btn_heard = ttk.Button(self.master, command=lambda f=freq: self.save_threshold(f))
            self.i18n_widgets.append((btn_heard, "heard"))
            btn_heard.grid(row=row + 3, column=col, pady=2, sticky="ew")

        # Let the content follow the window size
        for col in range(6):
            self.master.columnconfigure(col, weight=1)
        for row in (2, 6):  # slider rows
            self.master.rowconfigure(row, weight=1)

        self.status_label = ttk.Label(self.master, text="", foreground="blue")
        self.status_label.grid(row=10, column=0, columnspan=5, pady=5)
        self.master.protocol("WM_DELETE_WINDOW", self.on_close)

    def update_button_labels(self, active_freq):
        for f, button in self.start_buttons.items():
            if f == active_freq:
                button.config(text="■ Stop")
            else:
                button.config(text="▶ Start")

    # ---- Audio ----
    def toggle_tone(self, freq):
        if self.output_device_idx is None:
            self.set_status("no_device", "red")
            return

        channel = self.selected_channel.get()
        if self.playing_freq == freq:
            self.stop_tone()
            return

        self.stop_tone()
        self.playing_freq = freq
        self.stop_event.clear()

        self.update_button_labels(freq)

        def stream_loop():
            samplerate = self.stream_samplerate
            channels = self.stream_channels
            dtype = self.stream_dtype
            block_dur = 0.1
            N = int(samplerate * block_dur)
            current_gain_lin = None
            tau = 0.05
            dt = block_dur
            alpha = 1.0 - np.exp(-dt / tau)

            omega = 2 * np.pi * freq / samplerate
            phase = 0.0

            fade_ms = 5
            edgeN = max(1, int(samplerate * fade_ms / 1000.0))
            fade_in = np.ones(N, dtype=np.float32)
            fade_in[:edgeN] = np.linspace(0.0, 1.0, edgeN, dtype=np.float32)
            ones = np.ones(N, dtype=np.float32)
            did_fade_in = False

            try:
                with sd.OutputStream(
                    channels=channels,
                    samplerate=samplerate,
                    dtype=dtype,
                    blocksize=N,
                    device=(self.output_device_ref if self.output_device_ref is not None else self.output_device_idx),
                ) as stream:
                    while not self.stop_event.is_set():
                        target_db = self.gain_values[freq].get() + 4.0
                        target_lin = 10 ** (target_db / 20)
                        if current_gain_lin is None:
                            current_gain_lin = target_lin
                        else:
                            current_gain_lin += alpha * (target_lin - current_gain_lin)

                        n = np.arange(N, dtype=np.float32)
                        wave = np.sin(phase + omega * n) * current_gain_lin
                        phase = (phase + omega * N) % (2 * np.pi)

                        env = fade_in if not did_fade_in else ones
                        did_fade_in = True
                        wave *= env

                        if channels >= 2:
                            if self.selected_channel.get() == "left":
                                out = np.column_stack((wave, np.zeros_like(wave)))
                            else:
                                out = np.column_stack((np.zeros_like(wave), wave))
                        else:
                            out = wave

                        stream.write(encode_for_stream(out, dtype))

                    # Soft fade-out block (optional, happens when stream closes)
                    try:
                        if did_fade_in:
                            M = edgeN
                            n = np.arange(M, dtype=np.float32)
                            tail = np.sin(phase + omega * n) * np.linspace(1.0, 0.0, M, dtype=np.float32)
                            if channels >= 2:
                                if self.selected_channel.get() == "left":
                                    out = np.column_stack((tail, np.zeros_like(tail)))
                                else:
                                    out = np.column_stack((np.zeros_like(tail), tail))
                            else:
                                out = tail
                            stream.write(encode_for_stream(out, dtype))
                    except Exception:
                        pass

            except Exception as e:
                self.show_audio_error("stream-open/write", e)

        self.tone_thread = threading.Thread(target=stream_loop, daemon=True)
        self.tone_thread.start()
        self.set_status("playing", freq=freq, channel=channel)

    def stop_tone(self):
        if self.playing_freq is not None:
            self.stop_event.set()
            self.update_button_labels(None)
            self.playing_freq = None
            self.set_status("stopped")

    # ---- Measure & plot ----
    def save_threshold(self, freq):
        self.stop_tone()
        channel = self.selected_channel.get()
        dB = self.gain_values[freq].get()
        self.results[channel][freq] = round(dB, 1)
        self.set_status("saved", freq=freq, channel=channel, db=dB)
        print(f"{channel}: {freq} Hz = {dB:.1f} dB")
        if all(f in self.results[channel] for f in FREQUENCIES):
            self.check_plot_ready()

    def check_plot_ready(self):
        if all(f in self.results["left"] for f in FREQUENCIES) and all(f in self.results["right"] for f in FREQUENCIES):
            self.plot_results()

    def plot_results(self):
        _, ax = plt.subplots()
        plt.subplots_adjust(bottom=0.28)
        ax.set_xlabel(self.tr("frequency"), labelpad=2)
        x = FREQUENCIES
        y_left = [self.results["left"].get(f, None) for f in x]
        y_right = [self.results["right"].get(f, None) for f in x]
        ax.plot(x, y_left, marker='o', label=self.tr("left"))
        ax.plot(x, y_right, marker='o', label=self.tr("right"))
        ax.set_xlabel(self.tr("frequency"))
        ax.set_ylabel(self.tr("threshold"))
        ax.set_title(self.tr("profile"))
        ax.invert_yaxis()
        ax.legend()
        ax.set_xscale("log")
        ax.set_xticks(FREQUENCIES)
        ax.set_xticklabels(["100","250","500","750","1k","2k","3k","4k","5k","6k","7k","8k"])
        ax.axhspan(LOSS_THRESHOLD_DB, 0.0, color="#ffebee", alpha=0.5, zorder=0)
        ax.axhspan(-93.0, LOSS_THRESHOLD_DB, color="#e8f5e9", alpha=0.35, zorder=0)
        ax.text(120, LOSS_THRESHOLD_DB + 2, self.tr("loss_zone"), color="#b71c1c", fontsize=9)
        ax.text(120, -90, self.tr("expected"), color="#1b5e20", fontsize=9)

        def use_reference(channel):
            ref_side = channel
            other_side = "right" if channel == "left" else "left"
            affected = other_side

            # Differences only where both readings exist
            diffs = {}
            for f in FREQUENCIES:
                ref = self.results.get(ref_side, {}).get(f)
                other = self.results.get(other_side, {}).get(f)
                if ref is not None and other is not None:
                    diffs[f] = round(other - ref, 1)

            # Interpolate onto the EQ centers
            centers = FREQUENCIES
            diffs_on_centers = self._interp_dict_to_centers(diffs, centers)

            # Broadband base: positive diffs only (boost), heavily smoothed in log space, comb structure
            posdiff = {c: max(diffs_on_centers[c], 0.0) for c in centers}
            baseline_raw = self._smooth_positive(posdiff, passes=1)
            baseline = {c: round(min(baseline_raw[c], posdiff[c]), 1) for c in centers}
            residual = {c: round(posdiff[c] - baseline[c], 1) for c in centers}

            # Headroom: maximum positive net boost + 3 dB
            max_pos = max([baseline[c] + residual[c] for c in centers] + [0.0])
            headroom = round(max_pos + 3.0, 1)
            
            print(f"Baseline (broadband) for {affected}: {baseline}")
            print(f"Residual (comb) for {affected}: {residual}")
            print(f"Total headroom: {headroom} dB")

            try:
                self.update_freqcomp_dual(
                    baseline_gains=baseline,
                    residual_gains=residual,
                    affected_side=affected,
                    fmin=100.0,
                    fmax=8000.0,
                    n_bands=12,
                    headroom=headroom,
                )
                print(f"YAML updated: {CONFIG_PATH} (side: {affected})")
                self.show_correction_plot(baseline, residual, ref_side=ref_side, affected_side=affected)
            except Exception as e:
                print(f"YAML update failed: {e}")

        # Buttons at the bottom
        btn_ax1 = plt.axes([0.10, 0.10, 0.35, 0.05])
        btn1 = Button(btn_ax1, self.tr("ref_left"))
        btn1.on_clicked(lambda event: use_reference("left"))

        btn_ax2 = plt.axes([0.55, 0.10, 0.35, 0.05])
        btn2 = Button(btn_ax2, self.tr("ref_right"))
        btn2.on_clicked(lambda event: use_reference("right"))

        plt.show()

    # ---- Correction plot ----
    def show_correction_plot(self, baseline, residual, ref_side, affected_side):
        centers = FREQUENCIES

        # Lists in center order
        baseline_list = [float(baseline.get(f, 0.0)) for f in centers]
        residual_list = [float(residual.get(f, 0.0)) for f in centers]
        net_list = [round(b + r, 1) for b, r in zip(baseline_list, residual_list)]
        #zeros = [0.0] * len(centers)

        # Original thresholds
        orig_left = [self.results["left"].get(f, None) for f in centers]
        orig_right = [self.results["right"].get(f, None) for f in centers]

        # Corrected thresholds: affected side minus net gain
        if affected_side == "left":
            corr_left = [None if v is None else round(v - g, 1) for v, g in zip(orig_left, net_list)]
            corr_right = orig_right[:]  # unchanged
            #net_left, net_right = net_list, zeros
        else:
            corr_right = [None if v is None else round(v - g, 1) for v, g in zip(orig_right, net_list)]
            corr_left = orig_left[:]
            #net_left, net_right = zeros, net_list

        _, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(9, 8))
        plt.subplots_adjust(hspace=0.26, bottom=0.08)

        # Panel 1: original vs. corrected (audiogram)
        ax1.plot(centers, orig_left, marker="o", label=self.tr("original", side=self.tr("left")))
        ax1.plot(centers, orig_right, marker="o", label=self.tr("original", side=self.tr("right")))
        if affected_side == "left":
            ax1.plot(centers, corr_left, marker="o", linestyle="--", linewidth=2.0, label=self.tr("corrected", side=self.tr("left")))
        else:
            ax1.plot(centers, corr_right, marker="o", linestyle="--", linewidth=2.0, label=self.tr("corrected", side=self.tr("right")))
        ax1.set_title(self.tr("compare_title", side=self.tr(ref_side)))
        ax1.set_ylabel(self.tr("threshold"))
        ax1.invert_yaxis()

        # Shade the hearing zones
        loss_thresh = LOSS_THRESHOLD_DB
        ax1.axhspan(loss_thresh, 0.0, color="#ffebee", alpha=0.5, zorder=0)   # Hearing loss zone
        ax1.axhspan(-93.0, loss_thresh, color="#e8f5e9", alpha=0.35, zorder=0) # Expected range
        ax1.legend(loc="best")

        # Panel 2: filter gains (show what the filters do)
        ax2.plot(centers, baseline_list, marker="s", label=self.tr("base_boost"))
        ax2.plot(centers, residual_list, marker="^", label=self.tr("fine"))
        ax2.plot(centers, net_list, marker="o", linewidth=2.0, label=self.tr("total"))
        ax2.set_title(self.tr("gains_title", side=self.tr(affected_side)))
        ax2.set_xlabel(self.tr("frequency"))
        ax2.set_ylabel("Gain (dB)")
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc="best")

        # Log x axis with fixed ticks at the measured frequencies
        labels = ["100","250","500","750","1k","2k","3k","4k","5k","6k","7k","8k"]
        for ax in (ax1, ax2):
            ax.set_xscale("log")
            ax.set_xticks(centers)
            ax.set_xlim(min(centers) * 0.95, max(centers) * 1.05)
        ax2.set_xlabel(self.tr("frequency"))
        ax2.set_xticklabels(labels)
        ax1.tick_params(labelbottom=True)
        ax1.set_xticklabels(labels)

        plt.show()

    # ---- Helpers: EQ centers, interpolation and smoothing ----
    def _geq_centers(self, n_bands, fmin, fmax):
        return [fmin * (fmax / fmin) ** (i / (n_bands - 1)) for i in range(n_bands)]

    def _interp_dict_to_centers(self, measured_dict, centers):
        # Interpolate measured_dict (freq->gain) logarithmically onto the centers
        if not measured_dict:
            return {c: 0.0 for c in centers}
        pts = sorted(measured_dict.items())
        xs = [math.log10(f) for f, _ in pts]
        ys = [g for _, g in pts]

        def interp_log(x):
            if x <= xs[0]:
                return ys[0]
            if x >= xs[-1]:
                return ys[-1]
            for i in range(1, len(xs)):
                if x <= xs[i]:
                    x0, x1 = xs[i - 1], xs[i]
                    y0, y1 = ys[i - 1], ys[i]
                    t = (x - x0) / (x1 - x0)
                    return y0 + t * (y1 - y0)
            return ys[-1]

        out = {}
        for c in centers:
            out[c] = round(float(interp_log(math.log10(c))), 1)
        return out

    def _smooth_positive(self, gains_on_centers, passes=2):
        # Keep positive values only, then smooth repeatedly (logical moving average)
        centers = sorted(gains_on_centers.keys())
        vals = np.array([max(gains_on_centers[c], 0.0) for c in centers], dtype=float)
        if len(vals) >= 3:
            kernel = np.array([1, 2, 1], dtype=float) / 4.0
            for _ in range(passes):
                pad = np.pad(vals, (1, 1), mode='constant', constant_values=0.0)
                vals = np.convolve(pad, kernel, mode='valid')
        return {c: float(np.round(v, 1)) for c, v in zip(centers, vals)}

    # ---- YAML update ----
    def update_freqcomp_dual(self, baseline_gains, residual_gains, affected_side,
                             fmin=100.0, fmax=8000.0, n_bands=12, headroom=6.0):
        centers = FREQUENCIES

        # In the correct order of the centers
        baseline_list = [round(float(baseline_gains.get(c, 0.0)), 2) for c in centers]
        residual_list = [round(float(residual_gains.get(c, 0.0)), 2) for c in centers]
        zeros = [0.0] * n_bands

        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
            cfg.setdefault("filters", {})

        # Master headroom (overall)
        cfg["filters"].setdefault(
            "MasterVolume",
            {"type": "Gain", "parameters": {"gain": 0.0, "mute": False}},
        )
        cfg["filters"]["MasterVolume"]["parameters"]["gain"] = float(-abs(headroom))

        # EarGain: bring the reference channel back up to 0 dBFS (cancels the MasterVolume reduction).
        # The affected channel stays at 0 dB and is boosted via AvgBoost/FreqComp.
        for key in ("EarGain_L", "EarGain_R"):
            cfg["filters"].setdefault(
                key, {"type": "Gain", "parameters": {"gain": 0.0, "mute": False}}
            )
        if affected_side == "left":
            cfg["filters"]["EarGain_L"]["parameters"]["gain"] = 0.0
            cfg["filters"]["EarGain_R"]["parameters"]["gain"] = float(abs(headroom))
        else:
            cfg["filters"]["EarGain_L"]["parameters"]["gain"] = float(abs(headroom))
            cfg["filters"]["EarGain_R"]["parameters"]["gain"] = 0.0

        # Baseline boost as GraphicEqualizer (replaces the former AvgBoost)
        base_key_L = "AvgBoost_L"
        base_key_R = "AvgBoost_R"
        gains_L = baseline_list if affected_side == "left" else zeros
        gains_R = baseline_list if affected_side == "right" else zeros
        cfg["filters"][base_key_L] = {
            "type": "BiquadCombo",
            "parameters": {
                "type": "GraphicEqualizer",
                "freq_min": float(fmin),
                "freq_max": float(fmax),
                "gains": list(gains_L)
            },
        }
        cfg["filters"][base_key_R] = {
            "type": "BiquadCombo",
            "parameters": {
                "type": "GraphicEqualizer",
                "freq_min": float(fmin),
                "freq_max": float(fmax),
                "gains": list(gains_R)
            },
        }

        # Residual correction (comb structure)
        freq_key_L = "FreqComp_L"
        freq_key_R = "FreqComp_R"
        cfg["filters"].setdefault(
            freq_key_L,
            {
                "type": "BiquadCombo",
                "parameters": {
                    "type": "GraphicEqualizer",
                    "freq_min": float(fmin),
                    "freq_max": float(fmax),
                    "gains": [0.0] * n_bands,
                },
            },
        )
        cfg["filters"].setdefault(
            freq_key_R,
            {
                "type": "BiquadCombo",
                "parameters": {
                    "type": "GraphicEqualizer",
                    "freq_min": float(fmin),
                    "freq_max": float(fmax),
                    "gains": [0.0] * n_bands,
                },
            },
        )

        # Mirror correction: reference side according to its own loss relative to the mid band
        ref_side = "right" if affected_side == "left" else "left"
        mirror_mask = [(c in (100, 250)) or (c >= 4000) for c in centers]

        # 1) Mid-band reference of the reference ear (250..2000 Hz)
        mid_band = [250, 500, 750, 1000, 2000]
        ref_vals = self.results.get(ref_side, {})
        mid_vals = [ref_vals[f] for f in mid_band if f in ref_vals]
        ref_mid = float(np.mean(mid_vals)) if mid_vals else -60.0  # Fallback if values are missing

        # 2) Own loss relative to the mid band (only deterioration counts as positive)
        ref_def = {}
        for f in FREQUENCIES:
            v = ref_vals.get(f)
            if v is not None:
                ref_def[f] = max(0.0, v - ref_mid)

        # 3) Map onto the centers and smooth
        ref_def_centers = self._interp_dict_to_centers(ref_def, centers)
        ref_def_smooth = self._smooth_positive(ref_def_centers, passes=1)

        # 4) Apply mask and scaling
        mirrored = []
        for c, mask in zip(centers, mirror_mask):
            if mask:
                val = float(ref_def_smooth[c]) * MIRROR_SCALE
                val = max(0.0, min(val, MAX_REF_MIRROR_DB))
                mirrored.append(round(val, 2))
            else:
                mirrored.append(0.0)

        if affected_side == "left":
            cfg["filters"][freq_key_L]["parameters"]["gains"] = list(residual_list)
            cfg["filters"][freq_key_R]["parameters"]["gains"] = list(mirrored)
        else:
            cfg["filters"][freq_key_L]["parameters"]["gains"] = list(mirrored)
            cfg["filters"][freq_key_R]["parameters"]["gains"] = list(residual_list)

        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

        print(
            f"YAML written: Baseline->AvgBoost_L/AvgBoost_R (GEQ), Residual->FreqComp_{'L' if affected_side=='left' else 'R'}, "
            f"Headroom: {headroom} dB"
        )

    # ---- End ----
    def on_close(self):
        self.stop_tone()
        self.restore_camilladsp()
        self.master.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = HoertestApp(root)
    root.mainloop()
