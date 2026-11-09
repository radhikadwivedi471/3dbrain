# PROJECT STATUS

## Current phase

**Phase 10 — COMPLETE.** (Verified 2026-11-04. Phase 9.5 verified
2026-11-04, Phase 9 verified 2026-11-03.)
Phase 10 delivered the PySide6 desktop GUI shell around the existing
system (orchestration only — no scientific code in the GUI). Per the
master spec stop condition, work pauses here — no Phase 11 (no EXE
packaging, no live hardware acquisition).

`python -m pytest` — **343 passed, 0 failed, 0 errors, 0 skipped** (full
suite, MNE 1.11.0, pylsl 1.18.1, PySide6 6.12.0, Python 3.11.9).
Baselines: 395 passed at the Phase 10 baseline; 349 before Phase 10;
338 before Phase 9.5; 309 after the repo-cleanup pass (see
*Post-Phase-10 cleanup* below). The 395 → 309 reduction is that cleanup
pass, not a loss of coverage; the improvement round below added 34.

### Post-Phase-10 cleanup (branch `phase9-visualization`)

A cleanup pass on top of the Phase 10 baseline:

* **Repo hygiene** — `.gitignore` rewritten (it had been overwritten with
  pasted shell output), dead modules removed (`brain_sloreta/gui.py`,
  `brain_sloreta/brain.py`, `tstest_visualization.py`,
  `phase9_rollback_backup/`), stale validation PNGs dropped. `data/`
  (fsaverage download, 761 MB) and the recording corpus are ignored.
* **Single reference recording** — tests and validation drivers now run
  against `eeg data/eyeblinknishant.*` only. The other six
  BrainVision triplets were deleted; drivers abort with an explicit
  error if the reference recording is missing. Phase 6/7/8 numbers
  below were measured on the original seven-recording corpus and are
  kept as the historical record (`validation/*_validation_log.txt`).
* **Bug fixes** — GUI surfaces worker failures instead of sticking in
  RUNNING; `prepare_recorded_pipeline()` forwards bad-channel names to
  the inverse (was hardcoded to none) and rejects unknown names;
  `RealtimeStats` handed to readers is now a locked snapshot (all
  engine mutations are lock-guarded); `examples/validate_phase9.py`
  binds Qt to PySide6 like every other entry point; Qt thread joins can
  pump events during shutdown so a close during a run cannot hang.
* **UI restyle** — the GUI was reworked from the soft dashed/pill look
  to a lab-instrument / oscilloscope style: sharp panels, per-panel
  header bars, an EEG graticule with channel gutters and a time axis,
  and rectangular transport controls. (The config header strip, µV
  gutter labels, status row, state badge, diagnostics readout and
  footer added here were later stripped back out by the improvement
  round — see `c31a782` / `0790ec5`.)

Real-data GUI validation: `examples/validate_phase10.py` — all 33
checks passed (2026-11-08, log
`validation/phase10_validation_log.txt`, screenshot
`validation/phase10_gui_run1.png`).

### Improvement round (2026-11-07 – 2026-11-08)

Six stages on top of the cleanup, one commit each, full suite green
before every commit:

* **`f203695` fsaverage path** — `fetch_fsaverage_subjects_dir()` prefers
  the bundled `<project>/data/mne/MNE-fsaverage-data` copy and only
  calls `mne.datasets.fetch_fsaverage()` when `fsaverage/bem` is
  missing; the fetcher's machine-wide `SUBJECTS_DIR` write is therefore
  avoided. Cache hit verified (`prepare_anatomy(use_cache=True)`).
* **`7c2d81b` EEG paging** — the EEG panel pages its channels
  (contiguous, display-only: nothing is filtered, decimated or
  reordered) with `◀ ▶` pager buttons; the plot's ring buffer is reused,
  so a page switch costs no allocation. Originally 8 per page with a
  `CH 1-8/32 · 4p · 500 Hz` header readout; **`05eb777` raised the page
  size to 32** (so a 32-ch montage — the reference recording — fits one
  window untouched and only longer ones page) and removed that readout.
* **`c31a782` GUI declutter** — the duplicated configuration readout
  (header strip repeated in the cortex header), the `TRANSPORT` label
  and the footer's sampling-rate text were removed; `Model:` /
  `Device:` and the state message were left in place (both gone in
  `0790ec5`).
* **`f8af66d` cortex surface + colour** — the viewer now renders the
  **pial** surface (gyri/sulci instead of the smooth inflated mesh) in
  the **dorsal** view by default, with **TOP / SIDE** camera toggles,
  a visible **colour bar** and **`transparent=True`** so values below
  the low limit are not painted as if they were signal. Colour limits
  are **latched percentiles `[10, 60, 99.5]`** computed once from the
  first displayed estimate (`VisualizationConfig.clim`,
  `parse_clim()` / `_percentile_limits()`), so the scale no longer
  jumps between frames. The colour bar MNE drew for this was wide and
  tick-numbered; the dashboard now uses the compact `ColorScaleBar`
  instead (`colorbar=False`, see `05eb777`) while the renderer-level
  option stays covered by the visualization tests.
* **`47eae76` inverse prepare-once** — `SloretaEngine` derives the
  inverse operator once at construction (exactly the arguments
  `apply_inverse()` would pass: `nave`, `lambda2`, `method`,
  `method_params=None`, `copy="non-src"`) and every window runs with
  `prepared=True`. MNE's default re-ran that derivation per window —
  noise-covariance rescaling, regularized inverse, whitener and the
  Python-loop sLORETA `noisenorm`. `nave`/`lambda2`/`method` are
  constant, so the derivation is identical; `prepared=False` on the
  same operator reproduces the output **bit for bit** (tested), and a
  preparation failure falls back to the old path with a warning.
  Measured on this machine (18×1000 window, 25 interleaved runs,
  median): **358.6 ms → 271.8 ms per `estimate_window()` — 1.32×,
  −86.8 ms**; in the Phase 9 pipeline `apply_inverse` is the sLORETA
  cost, so the scientific stage shrinks by roughly a quarter.
* **Stage 6 validation** — `examples/validate_phase10.py` re-run after
  the round: **33/33 checks passed** (18.7 s) with the new surface,
  colour bar, TOP/SIDE toggles, EEG pager and decluttered header
  (screenshot above). `tests/test_visualization.py` 45 → 69,
  `test_sloreta.py` 18 → 21, `test_gui_window.py` 18 → 22.
* **`94082bb` stream publisher** — `examples/stream_recording.py`
  publishes the reference recording as a live LSL EEG stream for the
  GUI (standalone, no Qt; `--minutes` tiles the 37 s segment so one
  long-lived outlet keeps the inlet valid, `--speed`, `--start`,
  `--chunk`), using the existing Phase 7 transport plus the
  publisher-side handshake. Verified end to end: 17580/17580 samples
  published, clean close, exit 0.
* **`0790ec5` chrome removal** — every row that carried no information
  was dropped so the data gets the height: the `BRAIN sLORETA` header
  strip, the duplicated status message (`action_hint`, which said the
  same thing as the stream status line), the `STATE ●` badge, the
  `upd=… · sci=…` diagnostics readout and the `Model:` / `Device:`
  footer. **START / STOP / DETAILS now live in the EEG source row**,
  squeezed next to `DISCOVER / CONNECT / DISCONNECT`
  (`StreamListWidget(..., trailing=...)`) instead of owning a row, and
  the EEG channel gutter went 86 → 64 px with the `±N µV` label dropped
  (channel names only). ~115 px of chrome returned to the two panels.
  Failure text still had one home after this commit — the stream status
  line (`set_status(..., "error")`) — removed in turn by `05eb777`.
  Guard tests added: `test_empty_chrome_is_gone`,
  `test_transport_lives_in_the_source_row`. `test_gui_window.py`
  22 → 24.
* **`05eb777` last readouts out, 32-ch pages, compact colour scale** —
  the stream status line (`1 stream(s) found, 1 EEG.` / `No LSL streams
  found…`) and both panel-header readouts (`CH 1-8/32 · 4p · 500 Hz`,
  `fsaverage · oct6 · 8196 src`) are gone, so nothing on screen repeats
  what the panels already show. With no status line left, `_fail()`
  surfaces a message by opening the detail drawer, where `MODEL STATUS →
  detail` carries the text. **The EEG page size is now 32**
  (`MAX_PLOT_CHANNELS`), i.e. every channel of the reference recording
  in one window and paging only past that. MNE's integrated scalar bar
  (`colorbar=True`) — wide, with tick numbers nobody reads — is replaced
  by a **178 px `ColorScaleBar`** in the cortex header: the `hot` ramp
  sampled through matplotlib with `low` / `high` end labels and no
   numbers. Tests: `test_gui_window.py` 24 → 25
   (`TestColorScaleBar`), paging tests reworked for a 40-ch montage.
* **`a85e920` cleanup pass — dead code, duplicates, portability** —
  everything that existed but was never read is gone: `DeviceValidationError`,
  `bandpass_filter_epochs_or_raw()`, the three unused
  `RealtimeStats` means (`mean_preprocess_s` / `mean_sloreta_s` /
  `mean_end_to_end_s`, plus their six never-read sum/max fields and the
  engine-side accumulation), `VisualizationStats.mean_total_s` (and its
  `sum_total_s`/`max_total_s`), the `MainWindow.state_changed` signal
  with `_detail_text` / `_set_detail_text` / the dead `detail` argument
  of `_go()` (including every message string only it ever saw), and the
  unused `readout` parameter of `_panel_header()` with its `#readout`
  QSS block. Duplicates: `tests/recording_helpers.py` replaces the three
  copies of the find/load/slice recording helpers, and
  `examples/_common.py` (project-root bootstrap, `Log`,
  `VALIDATION_DIR`, `REFERENCE_RECORDING`) replaces the boilerplate all
  seven drivers repeated; `sys.exit` → `raise SystemExit` is now
  consistent. Portability: the code carries no machine-specific paths —
  the `D:\3dbrain` strings left in the driver docstrings are generalized
  to the project root — and
  `.gitignore` keeps the reference recording triplet, which is
  **committed (2.4 MB)** so a fresh clone runs the recorded-data tests
  instead of silently skipping them. Suite **343 passed**; Phase 10
  validation **33/33** (21.6 s, 2026-11-09).
* **Local streaming recordings — jaw clenching + walking** —
  `jawclenchingnishant` (2.1 MB, 32.0 s) and `Yug_Dev_D1_walking`
  (23.4 MB, 365 s) restored from the Recycle Bin into `eeg data/` and
  kept **local-only** (already gitignored; only `eyeblinknishant` ships
  with the repo). Both are 32 ch @ 500 Hz standard_1020 like the
  reference, so the Device Analyzer passes unchanged and the forward /
  inverse **cache fingerprints hit** — no model rebuild on connect. LSL
  streaming needed no code change:
  `python examples\stream_recording.py --recording <name>` (plus
  `--start/--minutes/--speed/--chunk`; `source_id` defaults to
  `brainvision-replay:<recording>`), one publisher at a time. The only
  test touched: `test_single_reference_recording_found` →
  `test_reference_recording_found` (the reference must be *present*, not
  the only one); every test still loads `eyeblinknishant` only. Verified
  2026-11-09: **343 passed**, both recordings discovered with complete
  triplets, smoke-streamed (15020 / 181630 samples, exit 0) and run
  through analyze + prepare_recorded_pipeline (analyzer ok, engine
  ready).


## Completed work

* Phase 0 — Project bootstrap
  * Package layout `brain_sloreta/` with module boundaries per the master spec
  * `pyproject.toml`, `requirements.txt`, `.gitignore`
  * `tests/`, `config/`, `cache/`, `examples/` directories
* Phase 1 — Configuration & foundation
  * `config.py`: frozen `ScientificConfig` with full validation, MNE
    `lambda2 = 1/snr²` convention, window/update sample helpers, fingerprint
  * `logging_setup.py`: idempotent root-logger setup, optional file handler
  * `eeg.py`: `CommonEEG` transport-agnostic data model with strict validation
  * `main.py`: entry point (logging + config report; GUI in Phase 10)
* Phase 2 — fsaverage + BEM + source space (`model.py`)
  * fsaverage fetch (one-time; data local at
    `D:\3dbrain\data\mne\MNE-fsaverage-data`, offline thereafter)
  * 3-layer EEG BEM (0.30/0.006/0.30 S/m), verified FIFF-id conductivities
  * oct6 white-surface source space, `add_dist=False`; 8196 sources (4098/hemi)
* Phase 3 — Device Analyzer (`device.py`)
  * `analyze_eeg()`: explicit issues for missing/ambiguous info; never
    infers geometry from a device name
  * `ElectrodeGeometry`: restricted dig montage + fiducials
  * Standard-montage fallback only via explicit `montage_name` when it fully
    covers the EEG channels
  * `make_mne_info()` / `info_with_geometry()`
* Phase 4 — Forward model, lead field, fingerprinted cache (`model.py`)
  * Fingerprints: anatomy/geometry/forward (SHA-256 of canonical JSON,
    µm-rounded positions); every cache dir carries a verified `meta.json`
  * Cache layout: `cache/{anatomy,forward,inverse}/<fp>/` with MNE-convention
    filenames (`-bem-sol.fif`, `-src.fif`, `-fwd.fif`, `-inv.fif`)
  * Invalidation per master spec §15: geometry change → forward+inverse
    rebuilt, anatomy reused
  * `build_forward()`/`prepare_forward()`: `trans=None` (MNE ≥1.8 standard
    montages are in the fsaverage/MRI frame), `LeadField` extraction with
    finiteness/nonzero validation
* Phase 5 — Inverse operator + sLORETA (`model.py`, `sloreta.py`)
  * `build_inverse()`/`prepare_inverse()`:
    - `mne.minimum_norm.make_inverse_operator`
    - noise covariance: `mne.make_ad_hoc_cov` (diagonal, V1 decision)
    - `loose="auto"` → MNE resolves to **0.2** for surface sources (build log:
      "Applying loose dipole orientations to surface source spaces: 0.2";
      stored `source_ori = 2` = free with orientation prior)
    - `depth=0.8`, `fixed="auto"`, `rank=None`, `use_cps=True`
    - average-reference projector added when geometry reference is
      "average" (stored `op["projs"]`; rank 17 of 18)
    - fingerprint `inverse_fingerprint` covers forward id, method, snr,
      depth, loose, noise_cov, bads
    - cache write/read via `mne.minimum_norm.{write,read}_inverse_operator`
      with verified `meta.json`; cache hit round-trip tested
  * `SloretaEngine.estimate_window()`: `EvokedArray` → projector applied →
    `apply_inverse(method="sLORETA", pick_ori=None, prepared=...)`; the
    inverse operator is prepared **once** in `SloretaEngine.__init__`
    (`prepare_inverse_operator` with the same arguments `apply_inverse`
    passes) and reused for every window, with `prepared=False` as a
    logged fallback; MNE computes sLORETA noise normalization at apply
    time (`noise_weight = reginv * sqrt(1 + sing²/λ²)`); rejects wrong shape,
    non-finite, and <2-sample windows with `SloretaError`; channel order
    is never reordered (test: swapping two rows changes the estimate)
  * `preprocess_window()`: `mne.filter.filter_data` (zero-phase FIR,
    firwin, 1–40 Hz from config) with 1 s reflect-padding, shape-preserving;
    config-driven corners verified (h_freq=20 attenuates 30 Hz); 50 Hz
    attenuated >80%, 10 Hz preserved >80%, channel order preserved
  * **Scientific round trip**: source planted under Cz, projected through
    the lead field, recovered by sLORETA at **2.69 mm** localization error
    (threshold ≤15 mm) with temporal envelope correlation **1.0000**
    (threshold >0.8)
  * Tests: `test_inverse.py` (9), `test_sloreta.py` (21),
    `test_fingerprints.py` (16), `test_forward.py` (10)
* Phase 6 — Recorded-EEG validation on the project's local BrainVision
  data (`recordings.py`, `tests/test_recorded_eeg.py`,
  `examples/validate_phase6.py`)
  * Recordings discovered at `eeg data/` (originally 7 complete
    `.vhdr/.eeg/.vmrk` triplets; **now 1** — `eyeblinknishant`, the
    reference recording; read-only, originals never modified);
    path overridable via `BRAIN_SLORETA_RECORDINGS_DIR`
  * `discover_recordings()` / `load_recording()` (MNE BrainVision reader)
    / `recording_to_commoneeg()` / `extract_window()` /
    `prepare_recorded_pipeline()` — the offline validation stack
  * Pipeline validated end-to-end on all 7 recordings (original
    corpus; see cleanup note — the suite now exercises
    `eyeblinknishant` only):
    BrainVision → MNE reader → CommonEEG → Device Analyzer
    (explicit `standard_1020` montage) → fingerprinted 32-ch forward
    + inverse (project cache) → 1–40 Hz preprocessing → sLORETA
  * Phase 6 reference decision: hardware reference is unknown/common
    (documented analyzer warning); analysis uses **average reference**
    (standard for 32-ch scalp EEG; inverse carries the matching
    projector; rank 31 of 32 verified in MNE whitener logs)
  * Representative windows validated per recording (start/middle/end;
    baseline EC/EO marker windows; jaw-clench and walking windows):
    all finite, shape (8196, 1000), determinism exact. Current tests
    run a 5-point window sweep over `eyeblinknishant` instead.
  * Stability: consecutive-window (0.25 s stride) source-map
    correlations per recording (eyeblink 0.9915–0.9993; lowest 0.5133
    on jawclenching — transient clench artifacts legitimately change
    maps between windows)
  * Performance: per-window preprocess+sLORETA **mean 563 ms,
    max 689 ms** (window budget 2000 ms); real-time budgets are a
    Phase 8 benchmarking concern
  * Validation log: `validation/phase6_validation_log.txt`
  * No source-localization *accuracy* claims from real data (no
    cortical ground truth); empirical noise covariance NOT required by
    this validation — remains the isolated designated refinement
* Phase 7 — LSL replay transport (`lsl_replay.py`,
  `tests/test_lsl_replay.py`, `examples/validate_phase7.py`,
  `recordings.slice_commoneeg()`)
  * Architecture (transport only, per master spec):
    recorded CommonEEG → LSL Replay Outlet → LSL Receiver → CommonEEG
    → same validated Device Analyzer / preprocessing / sLORETA engine;
    LSL never leaks past the `CommonEEG` boundary
  * Metadata convention `brain_sloreta.lsl/v1`: standard LSL fields
    (name/type=`EEG`/source_id/srate/float32 + channel labels/types/units)
    plus one JSON document under `desc/metadata_json` carrying reference,
    coordinate_frame, bads, device metadata verbatim, and the montage
    (positions + fiducials); deterministic, no plugin framework
  * `ReplayOutlet`: lifecycle construct → `perform_handshake()` →
    `start()` → `wait()`/`stop()` → `close()` (idempotent; drops the
    outlet so no orphaned streams remain); `speed=1.0` nominal cadence,
    `speed=0` accelerated, >1 accelerated; explicit per-sample nominal
    timestamps (monotonic in every mode); measured stats (samples sent,
    duration, effective rate)
  * **Connect handshake** (Windows/pylsl 1.18 finding): `open_stream()`
    can return before the data socket is ready, and samples pushed in
    that window are silently dropped by liblsl (observed: 0..N missing
    depending on timing). `perform_handshake()` therefore retries a
    one-sample warmup push until the receiver observes it, then drains
    leftovers — deterministic instead of timing-dependent; `start()`
    refuses to run without it
  * `LSLReceiver`: connect (`open_stream` + full metadata via
    `inlet.info()` — network discovery returns an empty `desc`),
    transport validation (shape/finiteness/strictly-increasing
    timestamps/effective rate within `SFREQ_TOLERANCE`), `to_common_eeg()`
    rebuilds the validated CommonEEG (montage included)
  * `compare_roundtrip()` report: max/mean/RMS abs error, count
    difference, channel order, timestamp monotonicity, effective rate
  * Validation on all 7 local recordings (original corpus; the suite
    now exercises `eyeblinknishant` only):
    - round-trip (5 s segments): **0 samples lost, worst max|err|
      1.862e-9 V** (float32 LSL quantization of µV-scale EEG; bound
      1e-7), channel order/types/reference/frame/bads/device metadata/
      montage/sfreq all preserved, effective rate 500.00 Hz, timestamps
      strictly monotonic at nominal cadence
    - realtime cadence (`speed=1.0`, 2 s window): receive duration
      1.93 s vs 2.00 s nominal, effective 518.8 Hz, exact round-trip
    - sLORETA direct vs LSL-received (shared engine, same window):
      cosine similarity **min 0.999999998962, max 0.999999999973**
      (bound >0.9999), identical peak vertex on all 7 recordings,
      all maps finite, shape (8196, 1000)
    - lifecycle: handshake (1 warmup attempt), clean close removes the
      stream (re-resolve times out), idempotent close
  * Tests: `test_lsl_replay.py` (**36**, was 60 on the 7-recording
    corpus) — metadata convention,
    discovery (+negative timeouts), round-trip × reference recording,
    sLORETA similarity × reference recording, realtime cadence,
    lifecycle, receiver
    validation units, compare/slice helpers
  * Validation log: `validation/phase7_validation_log.txt`
  * No accuracy claims: similarity compares the validated pipeline on
    identical data via two transports (transport equivalence, not
    source-localization accuracy)
* Phase 8 — Real-time EEG engine (`realtime.py`,
  `lsl_replay.pull_available()`, `tests/test_realtime.py`,
  `examples/validate_phase8.py`)
  * Locked parameters: window 2.0 s = **1000 samples**, update 0.25 s =
    **125 samples**, sfreq 500 Hz, 87.5 % overlap; no window shrinking
  * Sample-driven schedule: process when `total >= next_start + 1000`,
    then `next_start += 125` — window starts always land on multiples
    of 125; data bursts are caught up back-to-back (no dropped or
    restarted windows)
  * Rolling buffer (`RollingBuffer`): ring of capacity 16384 samples,
    absolute index `s -> s % capacity`; channel order/types/sfreq/
    reference/frame/bads/device metadata/montage seeded from the first
    `CommonEEG` and enforced afterwards (reorder or timestamp
    regression rejected loudly); overrun drops windows and counts them
    in `stats.windows_skipped`
  * Continuous preprocessing context: every call to the validated
    `preprocess_window()` wraps the window with a **context** of
    `context_samples = FIR length = 1651 samples` (derived at runtime
    from `mne.filter.create_filter`, 1–40 Hz @ 500 Hz) on the left,
    filters the widened slice, then takes the last 1000 columns —
    per-call widths 1000 (first window, no history yet), 1125, 1250,
    … up to 2651; the science function itself is unchanged
  * State machine: `DISCONNECTED -> CONNECTED -> BUFFERING -> READY ->
    PROCESSING -> READY -> STOPPING -> STOPPED -> DISCONNECTED`
    (close); `state_history` cleared on `start()`; `_set_state`
    suppresses running-state transitions once `stop_event` is set
    (stop-race fix); `stop(timeout=10)` idempotent and joins the
    thread (raises on orphan); `close()` = stop + source close
  * Model preparation (anatomy/forward/inverse) stays **outside** the
    engine — `RealtimeEngine` receives a ready `SloretaEngine` +
    `SampleSource`; the loop only does buffer → preprocess → estimate
  * Timing breakdown per result: `receive_s`, `buffer_s`,
    `preprocess_s`, `sloreta_s`, `total_scientific_s`,
    `end_to_end_s`; plus `RealtimeStats` (n_updates, n_errors,
    samples_received, windows_skipped, dropped_results,
    first_result_latency_s, mean/max aggregates)
  * LSL: new `LSLReceiver.pull_available(max_samples, timeout)`
    accumulates sub-sample pulls without discarding surplus (the
    existing `receive()` discards anything beyond the requested count
    and is unchanged) — transport-only change, no science touched
  * Validation (`examples/validate_phase8.py`, log
    `validation/phase8_validation_log.txt`, **all checks passed**):
    - cadence run (`speed=1.0`, 3000-sample segment): **17/17**
      windows, first result latency 2.50 s (2.0 s buffering + compute),
      schedule **exact +125**, first result shape (8196, 1000), all
      finite, 0 skipped, 0 errors
    - stress run (`speed=0` flood): 17/17, schedule exact +125,
      wall 8.40 s, 0 skipped, 0 errors (catch-up path)
    - **honest performance**: scientific processing
      **EXCEEDS the 250 ms update budget** (cadence mean 434.7 ms /
      max 527.3 ms; stress mean 451.5 ms / max 754.7 ms; matches the
      Phase 6 measurement of mean 563 ms) — reported as measured, no
      algorithm changes made to flatter the numbers
    - lifecycle: clean close (states connected → buffering → stopping
      → stopped → disconnected, stream removed from discovery)
  * Tests: `test_realtime.py` (**27**) — all 18 required test points
    (rolling buffer, sample schedule, catch-up, preprocessing context
    spy, engine loop, state machine, timing/stats, first-result
    contract, LSL integration × real recordings) plus extras; unit
    tests use a fake source + 18-ch session pipeline, integration
    tests replay real recordings through Phase 7 LSL; real
    `SloretaEngine` everywhere, no stubbed science
  * Known limitation: at 435–452 ms mean scientific cost the engine
    cannot sustain the nominal 250 ms cadence end-to-end; results are
    still correct and complete (every 125-sample advance is produced),
    but wall-clock output rate is ~2× nominal — a Phase 9+ concern
    (batching/GPU/optimization), not a correctness defect
* Phase 9 — 3D cortex visualization on fsaverage
  (`visualization.py`, `tests/test_visualization.py`,
  `examples/validate_phase9.py`; `WindowResult.vertices`,
  `SourceWindow.vertices`, `recordings.default_recordings_dir()`)
  * Scope: renders the Phase 8 `WindowResult` on ONE persistent MNE
    `Brain`; it never receives EEG, never preprocesses, never builds a
    forward/inverse and never runs sLORETA
  * Exact vertex mapping (never assumed): `SourceWindow` now carries the
    `stc.vertices` it was produced with; `WindowResult.vertices`
    propagates them; `CortexViewer` compares BOTH hemispheres
    element-wise (`np.array_equal`) with the source space `vertno`
    arrays and raises `VisualizationError` on mismatch, reversal,
    permutation or wrong shape. Mismatched shapes/rows and non-finite
    values are rejected; every `add_data` call uses the verified
    per-hemisphere vertex arrays.
  * Verified data facts (Phase 9): `src[hemi]['rr'][vertno]` matches the
    forward lead-field `source_rr` rows (max diff 0.0); inverse `src`
    `vertno` equals the anatomy `vertno`; oct6 uses the SAME vertex
    numbering on both hemispheres, so hemisphere identity comes from the
    per-hemisphere `add_data(hemi=...)` call, not from the numbers.
  * Threading: every MNE/VTK operation happens on the rendering (GUI)
    thread — `CortexViewer` records the thread that created it and
    rejects calls from any other thread; the Phase 8 worker calls the
    bridge's `on_result`, which only stores the newest pending estimate
    (latest-only, no queue/backlog) and never touches VTK; `pump()`
    renders the pending estimate on the GUI thread. Superseded estimates
    are counted (`dropped_count`), never queued.
  * Lifecycle/state: `ViewerState` `DISCONNECTED -> READY -> UPDATING ->
    READY`; any failure while updating restores `READY` (a bad frame can
    never leave the viewer stuck in `UPDATING`) and counts `n_errors`.
    `close()` is idempotent and closes the single Brain; the viewer is
    reusable across updates and never constructs a second Brain.
  * Timing separation: `VisualizationTimings` (`reduction_s`,
    `update_s`, `latency_s` = receipt at `on_result` -> render done) and
    `VisualizationStats` (n_updates/n_dropped/n_errors/mean/max) are
    independent of Phase 8 scientific timing, which is untouched.
  * Recording discovery: `default_recordings_dir()` resolves the active
    project's `D:\3dbrain\eeg data` only (env override still first); the
    old sibling path is no longer consulted. Subject data: cached local
    fsaverage only (no downloads, no network fallback).
  * Validation (`examples/validate_phase9.py`, log
    `validation/phase9_validation_log.txt`, **all checks passed**):
    real recording `eyeblinknishant` -> standard_1020 analyzer -> cached
    anatomy/forward/inverse -> Phase 7 LSL replay (real 1500 samples,
    `speed=1.0`) -> Phase 8 `RealtimeEngine` -> bridge -> visible
    onscreen Brain. Produced 5/5 engine updates in 16.5 s wall; 3 were
    rendered (2 superseded by the latest-only design, reported as
    dropped=2, errors=0, no backlog); both hemispheres present
    (`brain._actors['data'] == 2` after every update); LH/RH activity
    changed between frames (max|delta| 12.3 / 10.7); vertices verified
    on every rendered frame; one persistent Brain instance; screenshots
    `validation/phase9_update_01.png` and `phase9_update_last.png`;
    clean shutdown (stream removed, viewer closed). No synthetic EEG or
    synthetic source estimates anywhere.
  * Measured visualization cost (honest): reduction 47–80 ms; render
    0.7–1.8 s per frame on this machine (onscreen, full inflated mesh);
    full latency (queue + render) mean 1.42 s, max 1.86 s. At scientific
    cadence (~0.7 s) the newest-only viewer intentionally drops
    superseded frames instead of falling behind — displayed frames are
    always the newest estimate.
  * Tests: `test_visualization.py` (**69**) — init/local-subjects/no
    network, both hemispheres receiving data, exact vertex mapping
    (source rows vs anatomical positions, real estimate, mismatched/
    reversed/permuted/wrong-shape rejection), dimension and non-finite
    rejection with state recovery, reductions, persistent Brain
    identity/no actor accumulation, lifecycle/close/timing isolation,
    isolation from science/acquisition (no SloretaEngine/preprocess/
    model builders/LSL/recording imports), bridge latest-only,
    worker-thread non-rendering, foreign-thread rejection, error
    results ignored, latency recording and close semantics, `clim`
    contract and percentile latching, `show_view` camera switching
  * Note: in the validation script the engine stops only when the
    driver calls `stop()` (Phase 8 behavior); the driver therefore
    exits its pump loop as soon as all expected windows were produced
    and the pending slot is empty — no idle waiting.
* Phase 9.5 — Performance optimization (two areas only;
  `visualization.py`, `examples/validate_phase9.py`,
  `tests/test_phase9_5_performance.py`, `examples/profile_phase9.py`)
  * Bounded result consumption: `RealtimeCortexBridge` now holds an
    `engine` reference (`attach_engine()`) and drains the Phase 8
    result queue on every `pump()`/`stop()` (`drain_results()`), so the
    up-to-256-slot engine queue (each entry ~65.6 MB at 8196×1000
    float64) never retains delivered results (`drained_count`,
    post-run `queued_after = 0`). Engine semantics unchanged: the
    queue+callback dual emission in `realtime.py` was explicitly
    reverted to preserve Phase 8 behavior; only the consumer drains.
  * In-place MNE mesh update: after the first full `add_data` redraw
    (kept as-is), subsequent frames update via MNE 1.11's own
    data-change mechanism — per-hemisphere `_data[:]` assignment +
    `_update_colormap_range()` + `_update_current_time_idx(0)`, with
    limits replicated in add_data order (later hemisphere wins).
    Guarded by structural checks (overlay/actor/vertex identity via
    `np.array_equal`); any failure falls back to the legacy full
    redraw. Bitwise-identical displayed scalars/limits/colormap vs the
    legacy path (verified pre-implementation on MNE 1.11.0).
  * Measured (same harness/recording, 36 produced): total visual
    update 1390.8 → **662.1 ms mean** (median 1487 → 596); latency
    1708 → **796 ms**; mesh/data apply 1283 → **474 ms mean** (in-place
    steady-state frames 145–501 ms, once-per-viewer full redraw
    1.18–2.26 s); rendered 18 → **34 of 36**, superseded 18 → 2; max
    engine queue 12 → 3, drained 36/36; memory probe per-update traced
    growth +308 MiB → **−5.7 MiB (flat)**. `apply_inverse` NOT
    optimized as required (575 → 649 ms; run variance, reported
    honestly).
  * Validation (`examples/validate_phase9.py`, log
    `validation/phase9_5_validation_log.txt`, **all checks passed**):
    12 real windows from `eyeblinknishant`, 10 visual updates (2
    superseded), 9 in-place + 1 full redraw, engine drained=12 /
    queued_after=0, both hemispheres changed, vertices verified, one
    persistent Brain, screenshots, clean shutdown. Source-estimate
    SHA-256 bitwise identical to pre-change checksums (windows 0–2 +
    vertices).
  * Tests: `test_phase9_5_performance.py` (**11**) — drain-on-pump
    releases queued results (weakref), bounded production over 100
    cycles, latest-only with engine attached, `stop()` releases all,
    detached consumer never drains; first-frame-full then in-place
    (monkeypatched `remove_data`/`add_data` assert no legacy cycle),
    values/vertices/layers preserved, legacy-vs-in-place bitwise
    equality, off-thread rejection, clean close.
* Phase 10 — PySide6 desktop GUI shell (orchestration/presentation
  only: `brain_sloreta/gui/*`, `main.py`, `tests/conftest.py`,
  `tests/test_gui_state.py`, `tests/test_gui_window.py`,
  `examples/validate_phase10.py`)
  * Single Qt binding: `QT_API=pyside6` is set before the first
    qtpy/MNE import (process-wide in `tests/conftest.py`, enforced
    again in `brain_sloreta/gui/__init__.py` and the app/validation
    entry points) so the GUI and the pyvistaqt Brain share PySide6 —
    the whole 349-test suite passes under the switch.
  * Explicit state machine (`gui/state.py`, pure, no Qt): nine states
    (`DISCONNECTED, DISCOVERING, CONNECTING, ANALYZING_DEVICE,
    PREPARING, READY, RUNNING, STOPPING, ERROR`) with a single
    `TRANSITIONS` table; START only from READY, no duplicate START,
    DISCONNECT only from READY/ERROR (never while workers are active
    or RUNNING), `ERROR → DISCONNECTED` is the only error exit;
    observer + history for diagnostics.
  * Background workers (`gui/workers.py`): `DiscoveryWorker`
    (`pylsl.resolve_streams`, bounded 1.5 s) and `ConnectWorker`
    (resolve → `LSLReceiver.connect` → probe → `to_common_eeg` →
    `analyze_eeg` → `prepare_anatomy` → `prepare_recorded_pipeline`,
    staged via real `AppState` signals, receiver closed on failure);
    presentation-only `LatestEegSlot` (latest-only, thread-safe) +
    `TappedSampleSource` forwards the *same* validated `CommonEEG`
    objects to the plot without touching the scientific path.
  * Widgets (`gui/widgets.py`): professional dark theme,
    LSL stream list (Refresh/Connect/Disconnect with the transport and
    details controls merged into its source row, non-EEG rows
    unselectable), Device Analyzer panel, model-status panel (READY
    only when objects actually exist — never hard-coded), a bounded
    QPainter live-EEG plot (≤32 evenly spaced channels, 5 s window, no
    new dependency), and `CortexHost` (isolated embed of the Phase 9.5
    Brain window; falls back to a separate window with a visible
    message rather than moving visualization logic).
  * `MainWindow` (`gui/main_window.py`): thin orchestrator with
    injection seams (`viewer`, `viz_config`, `engine_factory`,
    `connect_factory`); one persistent viewer created on first connect
    and reused across Stop/Disconnect/reconnect (exactly one Brain);
    single 30 ms run tick pumps the Phase 9.5 bridge (`bridge.pump()`
    on the GUI thread, preserving the GUI-thread enforcement) + the
    EEG slot; visible `ERROR` state never swallows failures; ordered
    idempotent shutdown (engine → bridge → inlet → visualization →
    worker joins).
  * Entry point: `python -m brain_sloreta.main` → `run_app()`
    (`gui/app.py`).
  * Validation (`examples/validate_phase10.py`, log
    `validation/phase10_validation_log.txt`, **all 33 checks passed**):
    real `eyeblinknishant` replay (`D:\3dbrain\eeg data`, read-only,
    32 ch @ 500 Hz) through the production GUI — discovery, connect,
    metadata (32 ch/500 Hz/Fp1), model READY (fsaverage/oct6/8196),
    embedded cortex, START → 5 real estimates + 3 cortex renders + 2
    hemi layers + live EEG plot, in-place updates, STOP, restart (2
    more estimates), disconnect with viewer persistence, ordered
    shutdown (workers finished, inlet released, no `sloreta-realtime`
    thread, stream removed), GUI screenshot.
  * Tests: `test_gui_state.py` (**28**, pure transition-table coverage)
    + `test_gui_window.py` (**25** — fake-worker unit tests for
    discovery/connect/start-stop/error/reset/shutdown/persistent-viewer
    reuse, widget-level EEG plot/slot tests, channel paging, cortex
    camera toggles, and one real-data
    integration test replaying `eyeblinknishant` through the
    production connect/engine/viewer path asserting real estimates,
    cortex renders, in-place updates and GUI-thread-only rendering).

## Test inventory (full suite = 343)

| Module | Tests | Covers |
|---|---|---|
| `test_config.py` | 24 | ScientificConfig validation, lambda2, fingerprint dict |
| `test_eeg.py` | 18 | CommonEEG model |
| `test_device.py` | 15 | Device Analyzer, geometry, info building |
| `test_fingerprints.py` | 16 | fingerprint stability/invalidation, cache meta |
| `test_forward.py` | 10 | forward build, lead field, cache round-trip |
| `test_inverse.py` | 9 | inverse operator, cache, fingerprint invalidation |
| `test_sloreta.py` | 21 | engine contract, preprocessing, round-trip, prepared-once vs per-window equivalence |
| `test_recorded_eeg.py` | 22 | Phase 6: reference-recording load/metadata/analyzer/pipeline/window sweep/stability/timing (was 84 on 7 recordings) |
| `test_lsl_replay.py` | 36 | Phase 7: LSL metadata/discovery/round-trip/cadence/sLORETA-similarity/lifecycle/receiver validation (was 60 on 7 recordings) |
| `test_realtime.py` | 27 | Phase 8: rolling buffer, +125 schedule, catch-up, preprocessing context, engine loop, state machine, timing/stats, LSL integration |
| `test_visualization.py` | 69 | Phase 9: exact vertex mapping, both hemispheres, dims/non-finite, lifecycle/state recovery, single Brain, latest-only bridge, GUI-thread rendering, timing isolation, science/acquisition isolation; improvement round: `clim` contract, percentile latching, camera views |
| `test_phase9_5_performance.py` | 11 | Phase 9.5: engine-queue draining/memory release, bounded latest-only consumer, in-place update path (no legacy redraw cycle), bitwise legacy-vs-in-place equality, thread enforcement, clean close |
| `test_gui_state.py` | 28 | Phase 10: transition table coverage — legal walks, illegal START/duplicate START/busy DISCONNECT, STOP cycles, ERROR from every state, observer/history/predicates |
| `test_gui_window.py` | 25 | Phase 10: MainWindow with fake workers/engine (discovery/connect/ERROR/start-stop/shutdown/persistent viewer), EEG plot/slot widgets, 32-ch channel paging, camera toggles, chrome-removal/transport-row guards, colour-scale widget, real-data replay integration (production path) |
| `test_model_anatomy.py` | 9 | fsaverage, BEM, oct6 source space |
| `test_logging.py` | 3 | logging setup |

## Environment notes (MNE 1.11 API, verified)

* `mne.datasets.fetch_fsaverage()` returns `subjects_dir / "fsaverage"`
  (since 1.8) → pass `.parent` as `subjects_dir` to model builders.
  `fetch_fsaverage_subjects_dir()` prefers the bundled copy at
  `<project>/data/mne/MNE-fsaverage-data` and only reaches that fetcher when
  the copy is missing (the fetcher would write the `SUBJECTS_DIR` machine
  config when it is unset; the bundled path leaves it untouched).
* `ConductorModel` solved surfaces live in `bem["surfs"]`, keyed by FIFF ids.
* Source spaces: `type == "surf"`, hemisphere via `id`
  (101/102); src coords in meters vs FreeSurfer surfaces in mm.
* Built-in standard montages report `coord_frame="mri"` → forward uses
  `trans=None`.
* `apply_inverse` `pick_ori` accepts only `None`/`'normal'`/`'vector'`;
  loose=0.2 + `pick_ori=None` yields magnitude-like scalar estimates
  (time course tracks |waveform| — verified corr = 1.0).
* `mne.minimum_norm.{read,write}_inverse_operator`; forward's embedded
  `Info` lacks `projs` → build inverse Info with `create_info` +
  `RawArray.set_eeg_reference(projection=True)`.
* `mne.filter.create_filter` returns a time-domain FIR kernel (no
  `output=` kwarg in 1.11); use `mne.filter.filter_data` for windowed
  filtering.
* `InverseOperator` dict has `noisenorm` (not `noise_norm`); sLORETA
  factors are computed at apply time, not at operator-construction time.
* Inverse `methods` field stores the modality code (`FIFFV_MNE_EEG`),
  not the solver name; the solver is applied via the `method` argument.
* BrainVision: `read_raw_brainvision` gives data in volts, all-EEG
  channels, monotonic times (LostSamples markers become annotations,
  timestamps stay contiguous); the header `[Coordinates]` section is not
  parsed by MNE and its format is ambiguous → explicit standard_1020
  fallback (all GLACS-32 names covered).
* Brain API (Phase 9, verified): `Brain.add_data(remove_existing=...)`
  accepts only `None` (no `True`); the reliable layer counter is
  `brain._actors['data']` (2 after updating both hemispheres, 0 after
  `remove_data()`), whereas `plotter.actors` is unreliable; after
  `remove_data()` `brain.data` keeps stale hemi keys. Offscreen mode
  (`MNE_3D_OPTION_OFFSCREEN=true` + `pv.OFF_SCREEN=True` +
  `Brain(show=False)`) works, but `brain.screenshot()`/`save_image()`
  raise `RenderWindowUnavailable` offscreen — screenshots require an
  onscreen window. Constant data passed to `add_data` needs a
  `fmin < fmid < fmax` span (or an explicit clim), otherwise MNE raises
  "min must be < mid". On this machine an onscreen full-mesh update
  costs ~0.7–1.8 s (independent of `smoothing_steps`). After
  `remove_data()`, VTK framebuffer readback (`Brain.screenshot()`,
  `save_image()`, `vtkWindowToImageFilter`) returns all-black even
  though the window still displays correctly (`QScreen.grabWindow`
  captures the live content) — validation screenshots therefore use the
  Qt window grab.

## Environment notes (pylsl 1.18 API, verified)

* `resolve_byprop(prop, value, minimum=1, timeout=...)` (there is no
  `resolve_stream`; bulk discovery is `resolve_streams(wait_time)`).
* `StreamInfo.desc()` returns a pugixml element: only
  `append_child_value(name, value)` / `child_value(name)` — no
  `add_child`/`add_text`.
* Stream discovery on the network returns a StreamInfo with an **empty
  `desc`** (channel labels/types/units and metadata JSON are missing);
  fetch the full metadata with `inlet.info()` **after** `open_stream()`.
* `StreamOutlet.push_chunk(x, timestamp=...)`: the parameter is
  `timestamp` (singular) and accepts a per-sample list of floats;
  a float is the capture time of the most recent sample (earlier ones
  derived backward — non-monotonic across fast chunks, so use lists).
* `open_stream()` can return before the data socket is ready; samples
  pushed in that window are silently dropped by liblsl → the connect
  handshake (retry warmup until observed) is mandatory (Phase 7 finding).
* `del outlet` removes the stream (verified: re-resolve times out);
  inlet teardown after outlet removal logs a harmless
  "Stream transmission broke off … re-connecting" message.
* LSL transports `float32`: round-trip error vs float64 source data is
  quantization-level (measured ≤1.862e-9 V on µV EEG).

## Known V1 limitations

* **Noise covariance is ad-hoc diagonal** (`mne.make_ad_hoc_cov`).
  Empirical resting-noise covariance remains the isolated designated
  refinement (config isolates `noise_cov`); Phase 6 real-data validation
  did not demonstrate that it is required.
* Real recordings provide no cortical ground truth: Phase 6 validates
  correctness/stability only, never accuracy.
* The recordings' hardware reference is unknown (warning documented);
  analysis uses average reference (Phase 6 decision).
* GLACS-32 electrode positions from the `.vhdr` `[Coordinates]` section
  are not used (ambiguous format, `.bvef` file absent); standard_1020
  positions approximate the cap layout.
* Zero-phase FIR window filtering (with reflect-padding) is appropriate
  for V1 offline-quality windows; causal stateful filtering may replace it
  after Phase 8 latency benchmarking.
* **Phase 8 real-time budget exceeded (honest measurement)**: scientific
  processing (preprocess + sLORETA) averages ~435–452 ms, ~2× the 250 ms
  update budget; every window is still produced on the exact +125
  schedule, but wall-clock result cadence is ~2× nominal. No algorithm
  changes were made to improve timing — optimization is deferred.
* LSL transports float32: round-trip error is float32 quantization
  (measured ≤1.862e-9 V; bounded by test at 1e-7 V) — not bit-exact
  float64, but scientifically negligible (sLORETA cosine ≥0.9999999989).
* The connect handshake assumes liblsl's drop-before-socket-ready
  behavior; it is a transport-level workaround, not part of the science.
* **Visualization display rate (honest measurement)**: after the
  Phase 9.5 in-place mesh update, a full frame costs ~0.6 s mean
  (was ~0.7–1.8 s per legacy remove+add frame) — still slower than
  the 0.25 s nominal budget, so superseded frames still occur (Phase
  9.5 profiling: 2 of 36). The latest-only design guarantees the
  newest estimate is shown and never accumulates a backlog; further
  gains are bounded by MNE LUT recoloring of all 163842 mesh vertices
  per frame. GPU acceleration / reduced mesh density remain deferred;
  not a correctness defect.
* `brain.screenshot()`/`save_image()` fail in offscreen mode
  (`RenderWindowUnavailable`); automated screenshot validation requires
  an onscreen window. Offscreen rendering itself is supported and used
  by the test suite.
* Camera/view manipulation and interactive colormap controls remain out
  of scope (desktop shell delivered in Phase 10; camera controls were
  not requested).
* Phase 10 GUI: one Qt binding only (PySide6 pinned via `QT_API`);
  `pyqtgraph`/`PyQt5` may be present in the environment but are never
  imported by the app. The EEG plot is a lightweight QPainter view
  (≤32 displayed channels) — presentation only. No EXE packaging, no
  auto-updater, no plugin system and no live-hardware acquisition
  (Phase 11, explicitly not requested).

## Next step

Per the master spec stop condition: **STOP after Phase 10.** Phase 11
(EXE packaging, live hardware acquisition, installer/distribution) must
be explicitly requested before any further work.

## Important scientific decisions

* Anatomy, source space, BEM conductivity and inverse method are locked
  per the master spec; only `fsaverage`, `oct6`, `(0.30, 0.006, 0.30)` and
  `sLORETA` are accepted in V1 (enforced in `ScientificConfig`).
* `CommonEEG` is the only data structure crossing from acquisition into
  the scientific engine; LSL never leaks past `eeg.py`.
* No fake/placeholder science anywhere: unsupported steps fail loudly.
* Inverse preparation (like forward) is startup-only; the real-time loop
  (Phase 8) receives windows + a prepared engine only.
* Cache reuse is gated by verified `meta.json` fingerprint records —
  never by filename alone (master spec §14).
* Phase 6: real recordings are validated read-only; geometry comes from
  an explicitly configured standard montage (never inferred from the
  device name); unknown hardware reference is flagged, and the analysis
  reference (average) is a documented decision, not an assumption.
* Phase 7: LSL is a transport only — the scientific engine is unchanged
  and never sees LSL types; every stream carries the
  `brain_sloreta.lsl/v1` metadata convention so `to_common_eeg()` can
  reject unknown formats loudly instead of guessing; replay timestamps
  are the nominal cadence (measurement of transport, not wall clock).
* Phase 8: the real-time loop is sample-driven, not timer-driven —
  windows are defined by absolute sample indices (multiples of 125) so
  the 2 s/0.25 s contract holds regardless of wall-clock jitter;
  preprocessing context grows to the FIR length (1651 samples) so every
  call to the validated `preprocess_window()` sees a correctly filtered
  history; model preparation stays startup-only; timing is measured and
  reported honestly even though it exceeds the 250 ms budget.
* Phase 9: the viewer is a pure consumer of the Phase 8 `WindowResult`
  (no science/acquisition imports); source rows are mapped to mesh
  vertices only after an exact element-wise comparison with the source
  space `vertno` arrays (row order is never assumed); all MNE/VTK calls
  happen on the rendering thread, with the worker thread restricted to
  overwriting a single "latest" slot; a failed update always restores
  `READY`; visualization timing is measured separately from (and never
  perturbs) Phase 8 scientific timing; display drops superseded frames
  rather than building a backlog.
* Phase 9.5: optimization is performance-only and confined to the
  visualization layer — the sLORETA result is produced once and
  displayed bitwise-identically whether via legacy full redraw or the
  guarded in-place path; queue memory is bounded by the consumer
  draining, never by altering the engine's queue/callback semantics;
  `apply_inverse` and the scientific pipeline are deliberately left
  untouched and any regression in them must be reported, not
  hidden.
* Phase 10: the GUI is orchestration/presentation only — it contains no
  sLORETA math, no forward/inverse/BEM/source-space logic, no
  preprocessing and no device-analysis implementation; it calls the
  existing APIs (connect → `analyze_eeg` → `prepare_anatomy` →
  `prepare_recorded_pipeline` → `RealtimeEngine` → `CortexViewer`).
  State legality lives in one `TRANSITIONS` table, never in scattered
  booleans; workers never touch MNE/VTK (signals are queued to the GUI
  thread); the presentation EEG tap shares the engine's validated
  `CommonEEG` objects read-only (scientific path byte-for-byte
  unchanged); exactly one persistent Brain exists for the application
  lifetime; every failure becomes a visible ERROR state (never a
  swallowed exception); `QT_API=pyside6` is fixed before the first
  qtpy import so two Qt bindings can never coexist in one process.
