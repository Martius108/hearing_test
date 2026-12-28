# hearing_test

A small hearing test with automatic correction for the Raspberry Pi. It plays test tones, records your hearing threshold for each ear and writes a matching equalizer setup into [CamillaDSP](https://github.com/HEnquist/camilladsp).

> **This is a hobby project, not a medical device.** It does not replace a hearing test by an audiologist or doctor. Start with a low volume and be careful with boosted frequencies.

The user interface is available in English and German; switch with **DE / EN** at the top of the window. The choice is saved.

![Test window](Pictures/Test-en.png)

## How it works

1. Choose the left or right ear.
2. Do not change the system volume during the test. For each of the 12 frequencies (100 Hz to 8 kHz), press **Start**, move the slider to the quietest level you can still hear and press **Audible** (active once the tone has been started).
3. When both ears are complete, a chart shows both hearing profiles.
4. Set the boost with the slider below the chart (0 to 100 % of the measured difference, in steps of 10 %; default 50 %, `BOOST_FACTOR`). Full compensation often sounds too loud, so start with the default and adjust by ear, for example with a mono signal that should sit in the center. Then pick the reference ear. Only the other ear is boosted, at each frequency where it hears worse, by the chosen share of the difference measured there: up to 12 peaking filters are calculated so that their combined response matches this target. Both ears are attenuated by the same amount to keep headroom.
5. The result is written to the CamillaDSP configuration and shown in a second chart.

CamillaDSP is stopped automatically during the test and started again when you close the window.

## Requirements

- Raspberry Pi with Raspberry Pi OS (desktop)
- Stereo audio HAT, e.g. HiFiBerry, and headphones
- CamillaDSP running as a systemd service named `camilladsp`
- Passwordless `sudo` for `systemctl` on that service (otherwise stop and start it by hand)

## Installation

```bash
sudo apt install python3-venv python3-tk libportaudio2
python3 -m venv ~/venv-hoertest
~/venv-hoertest/bin/pip install -r requirements.txt
mkdir -p ~/hoertest ~/camilladsp/configs
cp hoertest/hoertest_gui.py ~/hoertest/
cp camilladsp/configs/hifiberry.example.yml ~/camilladsp/configs/hifiberry.yml
cp Desktop/hoertest.desktop ~/Desktop/
```

Check `device:` in the YAML file (find yours with `aplay -l`). The paths assume the user `pi`; adjust `CONFIG_PATH` in the script and `Exec=` in the desktop file if yours differs.

## Run

```bash
~/venv-hoertest/bin/python ~/hoertest/hoertest_gui.py
```

## Deutsch

Ein kleiner Hörtest mit automatischer Korrektur für den Raspberry Pi: Testtöne abspielen, Hörschwelle je Ohr messen und daraus einen Equalizer für CamillaDSP erzeugen. Die Anhebung des schlechteren Ohrs stellen Sie mit einem Regler ein (0 bis 100 % des gemessenen Unterschieds in 10-%-Schritten, Standard 50 %). Kein Medizinprodukt, ersetzt keine Untersuchung.
