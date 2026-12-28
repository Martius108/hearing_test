import tkinter as tk
from tkinter import ttk
import numpy as np
import sounddevice as sd
import threading
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider
import yaml
import re
import shutil
import signal
import sys
import subprocess
import os

# Fixed audio parameters
SAMPLERATE = 48000
FREQUENCIES = [100, 250, 500, 750, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000]
CHANNELS = ["left", "right"]
CONFIG_PATH = "/home/pi/camilladsp/configs/hifiberry.yml"
HEADROOM_DB = 3.0
BOOST_FACTOR = 0.5  # default share of the measured difference that gets boosted (full gain often sounds too loud); adjustable in the chart in 10 % steps
START_LEVEL_DB = -60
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
        "volume_hint": "Do not change the system volume during the test.",
        "ref_left": "Use left as reference", "ref_right": "Use right as reference",
        "original": "{side} (original)", "corrected": "{side} (corrected, calculated)",
        "applied": "✔ Correction for {channel} saved. Close this window to start CamillaDSP with it.",
        "applied_manual": "✔ Correction for {channel} saved. Restart CamillaDSP to apply it.",
        "save_failed": "Correction not saved: {msg}",
        "compare_title": "Thresholds: original vs. corrected (reference: {side})",
        "wanted": "Target ({pct} % of the difference)", "actual": "Filter response",
        "boost_label": "Boost (% of difference)",
        "gains_title": "Boost for {side} only (reference ear unchanged)",
    },
    "de": {
        "title": "Hörtest für Autokorrektur", "channel": "Kanal:", "language": "Sprache:",
        "left": "Links", "right": "Rechts", "heard": "✔ Hörbar",
        "audio_error": "Audiofehler: {msg}", "audio_error_in": "Audiofehler ({context}): {msg}",
        "no_device": "Kein passendes Ausgabegerät gefunden. Bitte ALSA/PipeWire prüfen.",
        "playing": "{freq} Hz läuft ({channel})", "stopped": "Ton gestoppt",
        "saved": "✔ {freq} Hz gespeichert für {channel} bei {db:.1f} dB",
        "frequency": "Frequenz (Hz)", "threshold": "Hörschwelle (dB)", "profile": "Hörprofil",
        "volume_hint": "Systemlautstärke während des Tests nicht ändern.",
        "ref_left": "Links als Referenz", "ref_right": "Rechts als Referenz",
        "original": "{side} (original)", "corrected": "{side} (korrigiert, berechnet)",
        "applied": "✔ Korrektur für {channel} gespeichert. Fenster schließen, dann startet CamillaDSP damit.",
        "applied_manual": "✔ Korrektur für {channel} gespeichert. CamillaDSP neu starten, damit sie wirkt.",
        "save_failed": "Korrektur nicht gespeichert: {msg}",
        "compare_title": "Schwellen: Original vs. Korrektur (Referenz: {side})",
        "wanted": "Ziel ({pct} % des Unterschieds)", "actual": "Filterkurve",
        "boost_label": "Anhebung (% des Unterschieds)",
        "gains_title": "Anhebung nur für {side} (Referenzohr unverändert)",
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

def _peaking_db(freqs, f0, bandwidth, gain, fs=SAMPLERATE):
    """Response in dB of one peaking biquad (RBJ cookbook, as used by CamillaDSP)."""
    z = np.exp(-2j * np.pi * np.asarray(freqs, dtype=float) / fs)
    w0 = 2 * np.pi * f0 / fs
    alpha = np.sin(w0) * np.sinh(np.log(2) / 2 * bandwidth * w0 / np.sin(w0))
    a = 10 ** (gain / 40)
    num = (1 + alpha * a) - 2 * np.cos(w0) * z + (1 - alpha * a) * z * z
    den = (1 + alpha / a) - 2 * np.cos(w0) * z + (1 - alpha / a) * z * z
    return 20 * np.log10(np.abs(num / den))


# One peaking filter per measured frequency, as wide as the distance to its neighbours (octaves)
# 1.5x the point spacing keeps the curve smooth between the measured frequencies
BANDWIDTHS = 1.5 * np.gradient(np.log2(FREQUENCIES))


def response_db(gains, freqs):
    return sum(_peaking_db(freqs, f0, bw, g) for f0, bw, g in zip(FREQUENCIES, BANDWIDTHS, gains))


def solve_gains(wanted):
    """Filter gains whose combined response hits the wanted boost at every measured frequency."""
    wanted = np.asarray(wanted, dtype=float)
    gains = wanted * 0.5
    for _ in range(20):
        now = response_db(gains, FREQUENCIES)
        jacobian = np.column_stack(
            [(response_db(gains + 0.01 * unit, FREQUENCIES) - now) / 0.01 for unit in np.eye(len(gains))]
        )
        gains = gains + np.linalg.solve(jacobian, wanted - now)
    return gains


def is_passthrough_mixer(mixer):
    """True for a stereo mixer that copies every channel unchanged."""
    channels = mixer.get("channels", {})
    mapping = mixer.get("mapping", [])
    return (
        channels.get("in") == channels.get("out") == len(mapping) == 2
        and all(
            not m.get("mute")
            and len(m.get("sources", [])) == 1
            and m["sources"][0].get("channel") == m.get("dest")
            and m["sources"][0].get("gain", 0) == 0
            and not m["sources"][0].get("mute")
            and not m["sources"][0].get("inverted")
            for m in mapping
        )
    )


def apply_correction(cfg, wanted, affected_side):
    """Replace the correction in a CamillaDSP config. Only the affected ear is boosted."""
    managed = ("MasterVolume", "EarGain_", "AvgBoost_", "FreqComp_", "Corr_")
    cfg = dict(cfg)
    filters = {k: v for k, v in (cfg.get("filters") or {}).items() if not k.startswith(managed)}
    mixers = {k: v for k, v in (cfg.get("mixers") or {}).items() if not is_passthrough_mixer(v)}
    pipeline = []
    for step in cfg.get("pipeline") or []:
        if step.get("type") == "Mixer" and step.get("name") not in mixers:
            continue
        if step.get("type") == "Filter":
            names = [n for n in step.get("names", []) if not n.startswith(managed)]
            if not names:
                continue
            step = {**step, "names": names}
        pipeline.append(step)

    gains = solve_gains(wanted)
    peak = float(np.max(response_db(gains, np.geomspace(20, 20000, 2000))))
    attenuation = round(max(peak, 0.0) + HEADROOM_DB, 1)
    filters["MasterVolume"] = {"type": "Gain", "parameters": {"gain": -attenuation, "mute": False}}
    pipeline.append({"type": "Filter", "channels": [0, 1], "names": ["MasterVolume"]})

    names = []
    for freq, bandwidth, gain in zip(FREQUENCIES, BANDWIDTHS, gains):
        if abs(gain) < 0.05:
            continue
        names.append(f"Corr_{freq}")
        filters[names[-1]] = {
            "type": "Biquad",
            "parameters": {
                "type": "Peaking",
                "freq": float(freq),
                "bandwidth": round(float(bandwidth), 4),
                "gain": round(float(gain), 2),
            },
        }
    if names:
        channel = CHANNELS.index(affected_side)
        pipeline.append({"type": "Filter", "channels": [channel], "names": names})

    cfg["filters"], cfg["pipeline"] = filters, pipeline
    if mixers:
        cfg["mixers"] = mixers
    else:
        cfg.pop("mixers", None)
    return cfg, gains, attenuation


def check_camilla_config(path):
    """Let CamillaDSP validate a config file; raise and delete the file if it rejects it."""
    binary = shutil.which("camilladsp") or "/usr/local/bin/camilladsp"
    if not os.path.exists(binary):
        print("camilladsp not found, the new config is not validated")
        return
    result = subprocess.run([binary, "--check", path], capture_output=True, text=True, timeout=10, check=False)
    if result.returncode != 0:
        os.remove(path)
        raise RuntimeError(f"CamillaDSP rejects the new config: {(result.stdout or result.stderr).strip()}")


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
        self.watch_id = None
        self.stop_event = threading.Event()
        self.levels = {}  # slider values for the audio thread
        self.audio_error = None
        self.heard_buttons = {}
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
            radio = ttk.Radiobutton(
                self.master, variable=self.selected_channel, value=ch, command=self.change_channel
            )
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
            scale.set(START_LEVEL_DB)
            self.levels[freq] = START_LEVEL_DB
            scale.config(command=lambda value, f=freq: self.levels.__setitem__(f, float(value)))
            scale.grid(row=row + 1, column=col, padx=5, sticky="ns")
            self.gain_values[freq] = scale

            btn = ttk.Button(self.master, text="▶ Start", command=lambda f=freq: self.toggle_tone(f))
            btn.grid(row=row + 2, column=col, pady=2, sticky="ew")
            self.start_buttons[freq] = btn

            btn_heard = ttk.Button(self.master, command=lambda f=freq: self.save_threshold(f))
            self.i18n_widgets.append((btn_heard, "heard"))
            btn_heard.grid(row=row + 3, column=col, pady=2, sticky="ew")
            btn_heard.state(["disabled"])  # enabled once the tone has been played
            self.heard_buttons[freq] = btn_heard

        # Let the content follow the window size
        for col in range(6):
            self.master.columnconfigure(col, weight=1)
        for row in (2, 6):  # slider rows
            self.master.rowconfigure(row, weight=1)

        hint = ttk.Label(self.master)
        hint.grid(row=9, column=0, columnspan=6, pady=(5, 0))
        self.i18n_widgets.append((hint, "volume_hint"))

        self.status_label = ttk.Label(self.master, text="", foreground="blue")
        self.status_label.grid(row=10, column=0, columnspan=6, pady=5)
        self.master.protocol("WM_DELETE_WINDOW", self.on_close)

    def update_button_labels(self, active_freq):
        for f, button in self.start_buttons.items():
            if f == active_freq:
                button.config(text="■ Stop")
            else:
                button.config(text="▶ Start")

    def change_channel(self):
        """Start the other ear from scratch, without the slider positions of the previous one."""
        self.stop_tone()
        for freq, scale in self.gain_values.items():
            scale.set(START_LEVEL_DB)
            self.levels[freq] = START_LEVEL_DB
            self.heard_buttons[freq].state(["disabled"])

    def watch_tone(self):
        if self.audio_error is not None:
            error, self.audio_error = self.audio_error, None
            if self.playing_freq is not None:
                self.heard_buttons[self.playing_freq].state(["disabled"])  # no tone, nothing to save
            self.stop_tone()
            self.show_audio_error("stream-open/write", error)
        elif self.playing_freq is not None:
            self.watch_id = self.master.after(200, self.watch_tone)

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
        self.audio_error = None
        self.heard_buttons[freq].state(["!disabled"])
        stop = self.stop_event = threading.Event()

        self.update_button_labels(freq)

        def stream_loop():
            samplerate = self.stream_samplerate
            channels = self.stream_channels
            left = channel == "left"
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
                    while not stop.is_set():
                        target_db = self.levels[freq] + 4.0
                        target_lin = 10 ** (target_db / 20)
                        if current_gain_lin is None:
                            current_gain_lin = target_lin
                        previous_gain_lin = current_gain_lin
                        current_gain_lin += alpha * (target_lin - current_gain_lin)

                        n = np.arange(N, dtype=np.float32)
                        gain = np.linspace(previous_gain_lin, current_gain_lin, N, dtype=np.float32)
                        wave = np.sin(phase + omega * n) * gain
                        phase = (phase + omega * N) % (2 * np.pi)

                        env = fade_in if not did_fade_in else ones
                        did_fade_in = True
                        wave *= env

                        if channels >= 2:
                            if left:
                                out = np.column_stack((wave, np.zeros_like(wave)))
                            else:
                                out = np.column_stack((np.zeros_like(wave), wave))
                        else:
                            out = wave

                        if stream.write(encode_for_stream(out, dtype)):
                            print("Audio underrun")

                    # Soft fade-out block (optional, happens when stream closes)
                    try:
                        if did_fade_in:
                            M = edgeN
                            n = np.arange(M, dtype=np.float32)
                            tail = np.sin(phase + omega * n) * np.linspace(current_gain_lin, 0.0, M, dtype=np.float32)
                            if channels >= 2:
                                if left:
                                    out = np.column_stack((tail, np.zeros_like(tail)))
                                else:
                                    out = np.column_stack((np.zeros_like(tail), tail))
                            else:
                                out = tail
                            stream.write(encode_for_stream(out, dtype))
                    except Exception:
                        pass

            except Exception as e:
                self.audio_error = e

        self.tone_thread = threading.Thread(target=stream_loop, daemon=True)
        self.tone_thread.start()
        self.set_status("playing", freq=freq, channel=channel)
        self.watch_id = self.master.after(200, self.watch_tone)

    def stop_tone(self):
        if self.playing_freq is not None:
            self.stop_event.set()
            # wait for the stream to close, a hardware device cannot be opened twice
            self.tone_thread.join(timeout=1)
            if self.watch_id is not None:
                self.master.after_cancel(self.watch_id)
                self.watch_id = None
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
        plt.close("all")  # only one set of result windows
        _, ax = plt.subplots()
        plt.subplots_adjust(bottom=0.34)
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
        ax.legend(loc="lower center")
        ax.set_xscale("log")
        ax.set_xticks(FREQUENCIES)
        ax.set_xticklabels(["100","250","500","750","1k","2k","3k","4k","5k","6k","7k","8k"])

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

            # Boost only where the other ear hears worse
            factor = self.boost_slider.val / 100.0
            wanted = [factor * max(diffs.get(f, 0.0), 0.0) for f in FREQUENCIES]

            try:
                gains, attenuation = self.write_correction(wanted, affected)
                print(f"YAML updated: {CONFIG_PATH} (side: {affected}, attenuation: {attenuation} dB)")
                self.set_status(
                    "applied" if self.camilladsp_auto_stopped else "applied_manual", "green", channel=affected
                )
            except Exception as e:
                print(f"YAML update failed: {e}")
                self.set_status("save_failed", "red", msg=e)
                return
            self.show_correction_plot(wanted, gains, factor, ref_side=ref_side, affected_side=affected)

        # Boost slider (0-100 % of the difference, 10 % steps)
        slider_ax = plt.axes([0.30, 0.19, 0.55, 0.04])
        self.boost_slider = Slider(slider_ax, self.tr("boost_label"), 0, 100,
                                   valinit=round(BOOST_FACTOR * 100), valstep=10, valfmt="%d %%")

        # Buttons at the bottom
        btn_ax1 = plt.axes([0.10, 0.10, 0.35, 0.05])
        btn1 = Button(btn_ax1, self.tr("ref_left"))
        btn1.on_clicked(lambda event: use_reference("left"))

        btn_ax2 = plt.axes([0.55, 0.10, 0.35, 0.05])
        btn2 = Button(btn_ax2, self.tr("ref_right"))
        btn2.on_clicked(lambda event: use_reference("right"))
        self.plot_buttons = (btn1, btn2)  # matplotlib drops widgets without a reference

        plt.show()

    # ---- Correction plot ----
    def show_correction_plot(self, wanted, gains, factor, ref_side, affected_side):
        centers = FREQUENCIES
        orig = {ch: [self.results[ch][f] for f in centers] for ch in CHANNELS}
        # Calculated (not measured) thresholds of the affected ear with the filters applied
        corrected = [v - g for v, g in zip(orig[affected_side], response_db(gains, centers))]

        _, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(9, 8))
        plt.subplots_adjust(hspace=0.26, bottom=0.08)

        # Panel 1: original vs. corrected (audiogram)
        for ch in CHANNELS:
            ax1.plot(centers, orig[ch], marker="o", label=self.tr("original", side=self.tr(ch)))
        ax1.plot(centers, corrected, marker="o", linestyle="--", linewidth=2.0,
                 label=self.tr("corrected", side=self.tr(affected_side)))
        ax1.set_title(self.tr("compare_title", side=self.tr(ref_side)))
        ax1.set_ylabel(self.tr("threshold"))
        ax1.invert_yaxis()

        ax1.legend(loc="best")

        # Panel 2: filter gains (show what the filters do)
        curve = np.geomspace(min(centers), max(centers), 500)
        ax2.plot(centers, wanted, "o", label=self.tr("wanted", pct=round(factor * 100)))
        ax2.plot(curve, response_db(gains, curve), label=self.tr("actual"))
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

    # ---- YAML update ----
    def write_correction(self, wanted, affected_side):
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        cfg, gains, attenuation = apply_correction(cfg, wanted, affected_side)
        # write next to the file and swap, so an interrupted write cannot destroy the config
        target = os.path.realpath(CONFIG_PATH)
        with open(target + ".tmp", "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
        check_camilla_config(target + ".tmp")
        os.replace(target + ".tmp", target)
        return gains, attenuation

    # ---- End ----
    def on_close(self):
        self.stop_tone()
        self.restore_camilladsp()
        plt.close("all")
        self.master.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = HoertestApp(root)

    def on_terminal_closed(signum, frame):
        app.restore_camilladsp()
        os._exit(0)

    # closing the terminal window would otherwise end the program with CamillaDSP still stopped
    signal.signal(signal.SIGHUP, on_terminal_closed)
    signal.signal(signal.SIGTERM, on_terminal_closed)

    def wake_up():
        root.after(200, wake_up)  # Python handles signals only while it runs code, not inside Tk's wait

    wake_up()
    root.mainloop()
