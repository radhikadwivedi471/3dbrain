# brain-sloreta

Standalone scientific desktop application for **real-time EEG source localization
using sLORETA** (MNE-Python).


https://github.com/user-attachments/assets/f1ea9f3d-e170-415a-aaf4-231b0bf06100



## Pipeline

```
LiveAmp / BrainVision / LSL   OR   Recorded EEG / LSL replay
                  ↓
             Common EEG
                  ↓
          Device Analyzer
                  ↓
     fsaverage + 3-layer BEM (0.30 / 0.006 / 0.30 S/m)
                  ↓
          oct6 cortical sources
                  ↓
        electrode geometry → forward model → lead field
                  ↓
           inverse operator (sLORETA)
                  ↓
     rolling EEG window (2.0 s window, 0.25 s updates @ 500 Hz)
               
```

Model preparation (BEM, source space, forward, inverse) happens **once at
startup**, never inside the real-time loop. Cached models are fingerprinted and
only reused when all relevant parameters match.

## Requirements

* Python 3.11+
* See `requirements.txt` (MNE, NumPy, SciPy, PySide6, pylsl,
  matplotlib, pyvista, pyvistaqt)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The full distribution bundle ships the MNE `fsaverage` template in
`data/mne/`; a plain GitHub clone does not include it (`data/` is
gitignored, 761 MB), so the first model preparation downloads the
template once and the application then runs offline. Every path is
derived from the project's own location, so the clone can live anywhere
on disk — there are no machine-specific paths in the code.

## Run

```powershell
python -m brain_sloreta.main
```

To feed it recorded data (one publisher per console), or cycle through
every recording in `eeg data/` (30 s each, one continuous LSL stream,
looping until Ctrl+C):

```powershell
python examples\stream_recording.py                  # one recording
python examples\stream_recording.py --cycle          # playlist, 30 s each, forever
python examples\stream_recording.py --cycle 10 --minutes 5   # bounded playlist
```

### Live hardware streams

Besides recordings, the GUI connects to live LSL streams published by
acquisition software (LiveAmp / BrainVision Recorder and any other
vendor that streams LSL). A stream is accepted only when it meets all
of:

* stream `type` = `EEG`
* at least 8 EEG channels
* channel labels present and resolvable — either a standard 10–20
  montage or the stream's own BrainVision channel metadata; geometry is
  never guessed from a device name
* sampling rate 500 Hz (±5%)
* strictly increasing timestamps (seconds)
* channel units in volts (a warning is logged otherwise)

## Test

```powershell
python -m pytest
```

The suite runs **377 tests** and is organized as:

1. pure unit tests (`tests/test_config.py`, `tests/test_eeg.py`, …)
2. scientific/model integration tests (Phases 2–5)
3. LSL/replay tests (Phase 7)
4. GUI tests (Phase 10)
5. end-to-end tests

Every test and validation driver runs against the single reference
recording `eeg data/eyeblinknishant.*`, which is committed with the
repository, so a fresh clone runs the recorded-data tests instead of
skipping them. Other recordings may sit in `eeg data/` for manual use —
they are ignored by git and never loaded by the tests — and are streamed
with `python examples\stream_recording.py --recording <name>` or cycled
through with `--cycle`
(`python examples\stream_recording.py --help` lists the options).

## Project layout

```
brain_sloreta/
├── main.py           # entry point (python -m brain_sloreta.main)
├── eeg.py            # CommonEEG + LSL acquisition boundary
├── device.py         # Device Analyzer / metadata validation (Phase 3)
├── model.py          # fsaverage, BEM, source space, forward, inverse, cache
├── sloreta.py        # real-time preprocessing + sLORETA
├── realtime.py       # RealtimeEngine worker + RealtimeStats
├── lsl_replay.py     # recorded EEG → LSL stream replay
├── recordings.py     # discovery + prepare_recorded_pipeline for raw files
├── visualization.py  # cortex / sensor figure helpers
├── config.py         # central scientific configuration
├── logging_setup.py
└── gui/              # PySide6 desktop shell (Phase 10)
    ├── app.py            # QApplication bootstrap
    ├── main_window.py    # layout, state machine, run loop
    ├── widgets.py        # theme, EEG oscilloscope, cortex host
    ├── workers.py        # QThread bridges
    └── state.py          # AppState enum
```

## Scientific notes (V1)

* Anatomy: MNE/FreeSurfer `fsaverage` template (individual MRI out of scope).
* BEM: 3-layer EEG, conductivity `(0.30, 0.006, 0.30)` S/m — V1 MNE modeling
  assumptions, not universal biological constants.
* Source space: cortical surface, MNE `oct6` (candidate grid, not the
  visualization mesh).
* Inverse: sLORETA via `mne.minimum_norm` (actual MNE inverse operator; no
  placeholder implementations).
* Electrode geometry is never inferred from a device name; missing or ambiguous
  geometry is reported explicitly, never silently guessed.

See `PROJECT_STATUS.md` for the current development phase.
