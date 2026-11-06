"""Phase 6 validation driver: full offline pipeline on the reference recording.

Runs on ``eyeblinknishant`` (the project's single test recording):

    load → CommonEEG → Device Analyzer → model/cache compatibility
    → window extraction → preprocessing → sLORETA

and writes a validation log with measured metadata, per-window timing and
stability metrics. No source-localization accuracy claims are made (real
recordings provide no cortical ground truth).

Usage (from the project root):

    python examples/validate_phase6.py
"""

from __future__ import annotations

import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from brain_sloreta.config import default_config  # noqa: E402
from brain_sloreta.device import analyze_eeg  # noqa: E402
from brain_sloreta.logging_setup import setup_logging  # noqa: E402
from brain_sloreta.model import prepare_anatomy  # noqa: E402
from brain_sloreta.recordings import (  # noqa: E402
    discover_recordings,
    extract_window,
    load_recording,
    prepare_recorded_pipeline,
    recording_to_commoneeg,
)
from brain_sloreta.sloreta import preprocess_window  # noqa: E402

LOG_DIR = PROJECT_ROOT / "validation"
LOG_PATH = LOG_DIR / "phase6_validation_log.txt"

WINDOW_SAMPLES = 1000
UPDATE_SAMPLES = 125


def main() -> int:
    setup_logging()
    config = default_config()
    lines: list[str] = []

    def log(msg: str = "") -> None:
        lines.append(msg)
        print(msg)

    log("Phase 6 recorded-EEG validation")
    log(f"generated_utc: {datetime.now(timezone.utc).isoformat()}")
    log(f"config: sfreq={config.sampling_rate}, window={config.window_seconds}s, "
        f"update={config.update_seconds}s, method={config.inverse_method}, "
        f"lambda2={config.lambda2:g}, noise_cov={config.noise_cov}")
    log()

    # Single-recording scope: every validation driver uses eyeblinknishant.
    recordings = [
        r for r in discover_recordings() if r.name == "eyeblinknishant"
    ]
    if not recordings:
        log("FATAL: reference recording 'eyeblinknishant' not found.")
        return 1

    log(f"recordings used: {len(recordings)}")
    for rec in recordings:
        size_mb = rec.eeg_path.stat().st_size / 1e6
        log(f"  - {rec.name}: {rec.vhdr_path.name} "
            f"({rec.eeg_path.stat().st_size:,} bytes, {size_mb:.1f} MB), "
            f"triplet complete: {rec.exists}")
    log()

    # Shared model (built once; cached by fingerprint)
    anatomy = prepare_anatomy(config)
    first = recordings[0]
    raw0 = load_recording(first.vhdr_path)
    eeg0 = recording_to_commoneeg(raw0, source_name=first.name)
    report0 = analyze_eeg(eeg0, config, montage_name="standard_1020")
    if not report0.ok:
        log(f"FATAL: device validation failed: {report0.issues}")
        return 1
    engine, geometry = prepare_recorded_pipeline(anatomy, report0, config)
    log(f"model: {len(geometry.ch_names)} channels -> "
        f"{engine.method} engine ready "
        f"(avg-ref analysis, standard_1020 fallback geometry)")
    log()

    timings_ms: list[float] = []
    all_finite = True

    for rec in recordings:
        raw = load_recording(rec.vhdr_path)
        eeg = recording_to_commoneeg(raw, source_name=rec.name)
        report = analyze_eeg(eeg, config, montage_name="standard_1020")
        log(f"[{rec.name}]")
        log(f"  sfreq={eeg.sfreq:g} Hz, channels={eeg.n_channels}, "
            f"duration={eeg.duration:.1f} s, reference={eeg.reference!r}")
        log(f"  analyzer: ok={report.ok}, warnings={list(report.warnings)}")
        if not report.ok:
            log(f"  issues: {list(report.issues)}")
            all_finite = False
            log()
            continue

        # three representative windows + timing
        starts = (500, eeg.n_times // 2, eeg.n_times - WINDOW_SAMPLES - 500)
        peak_amplitudes = []
        for start in starts:
            window = extract_window(eeg, start, WINDOW_SAMPLES)
            t0 = time.perf_counter()
            filtered = preprocess_window(window, eeg.sfreq, config)
            source = engine.estimate_window(filtered, t0=start / eeg.sfreq)
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            timings_ms.append(elapsed_ms)
            peak = float(np.abs(source.data).max())
            peak_amplitudes.append(peak)
            ok_finite = bool(np.isfinite(filtered).all() and np.isfinite(source.data).all())
            all_finite &= ok_finite
            log(f"  window @ {start / eeg.sfreq:7.2f} s: shape={source.data.shape}, "
                f"peak|src|={peak:.3g}, finite={ok_finite}, "
                f"preprocess+sLORETA={elapsed_ms:.0f} ms")

        # stability: consecutive overlapping windows around the middle
        maps = []
        mid = eeg.n_times // 2
        for i in range(4):
            start = mid + i * UPDATE_SAMPLES
            window = extract_window(eeg, start, WINDOW_SAMPLES)
            filtered = preprocess_window(window, eeg.sfreq, config)
            source = engine.estimate_window(filtered, t0=start / eeg.sfreq)
            maps.append(np.max(np.abs(source.data), axis=1))
        corrs = [
            float(np.corrcoef(a, b)[0, 1])
            for a, b in zip(maps[:-1], maps[1:])
        ]
        log(f"  stability (consecutive-window map corr): "
            f"min={min(corrs):.4f}, max={max(corrs):.4f}")
        log()

    log("summary")
    log(f"  all windows finite: {all_finite}")
    log(f"  per-window preprocess+sLORETA: mean={np.mean(timings_ms):.0f} ms, "
        f"max={np.max(timings_ms):.0f} ms (window budget "
        f"{WINDOW_SAMPLES / config.sampling_rate * 1e3:.0f} ms)")
    log("  NOTE: real recordings provide no cortical ground truth; this log "
        "validates pipeline correctness/stability only, not accuracy.")
    log("  NOTE: hardware reference unknown -> average-reference analysis "
        "(documented Phase 6 decision).")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nlog written: {LOG_PATH}")
    return 0 if all_finite else 1


if __name__ == "__main__":
    raise SystemExit(main())
