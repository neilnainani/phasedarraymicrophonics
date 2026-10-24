#######################################
#
#      Phased Array Microphonics
# Configuration for the array-response model
#
# Every number here was chosen from an analysis of the
# Grid_X*_Y*_Z* sweep recordings (Fall 2026); the reason
# for each value is written next to it.
#
#######################################

import os
from dataclasses import dataclass, field, asdict

_HERE = os.path.dirname(os.path.abspath(__file__))


@dataclass
class DataConfig:
    # --- Where things live ---
    micrecord_dir: str = os.path.normpath(os.path.join(_HERE, "..", "..", "MICRECORD"))
    # Session folder the Grid_* takes are read from (collect_dataset_point.py writes here).
    # The first run's 23 takes sit directly in MICRECORD/; point this at micrecord_dir to use them.
    recordings_dir: str = os.path.join(micrecord_dir, "Oct2026recordings")
    dry_sweep_file: str = "dry_sweep.wav"   # read from micrecord_dir
    grid_prefix: str = "Grid_"
    cache_file: str = os.path.join(_HERE, "data", "ir_dataset.pt")
    report_dir: str = os.path.join(_HERE, "data")

    # --- Capture format (what collect_dataset_point.py writes) ---
    capture_sr: int = 44100
    mic_ids: tuple = (2, 3, 4)          # Mic1 is intentionally not part of the grid dataset
    expected_duration_s: float = 5.0

    # --- Excitation: exponential sine sweep in dry_sweep.wav (measured 20 Hz -> 20 kHz in 3.0 s) ---
    sweep_f1: float = 20.0
    sweep_f2: float = 20000.0
    sweep_duration_s: float = 3.0

    # --- Usable band ---
    # Measured impulse-response peak-to-noise per octave, Oct 2026 session: 63 Hz 23 dB,
    # 125 Hz 38 dB, 250 Hz 41 dB, 500 Hz 49 dB, 1-4 kHz 52-56 dB (the first run had only
    # 1-4 dB below 500 Hz). Below ~100 Hz the sweep is noise-limited; above ~9-10 kHz the
    # recordings contain no sweep energy. Everything outside this band is noise.
    band_lo_hz: float = 100.0
    band_hi_hz: float = 7500.0

    # --- Impulse-response extraction ---
    deconv_regularization: float = 1e-4  # Tikhonov term, relative to peak |X(f)|^2 of the sweep
    onset_threshold_db: float = 20.0     # take onset = first point within 20 dB of the envelope peak
    onset_search_ms: float = 50.0
    pre_roll_ms: float = 5.0             # keep 5 ms before the onset so no mic's direct sound is cut
    ir_length_s: float = 0.35            # Oct 2026: RT60 ~0.35 s above 1 kHz, ~0.8 s at 125-250 Hz;
                                         # each octave reaches its noise floor by 0.26-0.36 s (median)

    # --- Quality gates (validate_dataset.py) ---
    min_ir_pnr_db: float = 30.0          # all current takes measure ~40-60 dB
    clip_level: float = 0.999


@dataclass
class ModelConfig:
    model_sr: int = 16000       # speech application + no energy above ~10 kHz in the data
    # Target = log energy in 16 mel bands (100-7500 Hz) x 64 ms frames (6 frames per IR).
    # Finer targets are not predictable from position: in a reverberant room the fine detail of
    # an IR changes randomly within ~0.1 m. Re-checked on the Oct 2026 2-D grid (leave-one-out over
    # interior points): at 16 bands x 16 ms, 4-neighbour interpolation does no better than the
    # room average (1.79 vs 1.78 dB); at 16 bands x 64 ms it clearly does (1.14 vs 1.24 dB).
    n_fft: int = 2048           # 128 ms window
    hop: int = 1024             # 64 ms hop
    log_eps: float = 1e-10
    n_mels: int = 16

    # Positional encoding / network size, re-chosen on the Oct 2026 2-D grid by 5-fold
    # cross-validation over the 10 interior non-test points (2 seeds each, 1500 steps):
    #   pos_freqs 0/1/2/3/4 -> 1.079/1.071/1.061/1.108/1.102 dB; a smooth spatial prior still wins.
    #   hidden x layers 64x3 / 128x4 / 256x6 -> 1.089 / 1.061 / 1.058 dB.
    #   Baselines on the same folds: room average 1.228, nearest 1.180, 4-neighbour interp 1.138 dB.
    # 128x4 matches the larger net at ~1/7 the parameters. (First run, 1-D line: same choices.)
    pos_freqs: int = 2
    # Encoding for the (band, time) query coordinates; 2^3 cycles resolves a 16x6 grid.
    tf_freqs: int = 4
    mic_embed_dim: int = 8
    hidden: int = 128
    layers: int = 4
    skip_at: int = 2            # re-inject the input half-way (NeRF-style)
    # Constant axes (X and Z in the current grid) collapse to 0 instead of dividing by zero.
    min_pos_half_range_m: float = 1.0


@dataclass
class TrainConfig:
    seed: int = 0
    # Interpolation hold-out: the 5 interior points marked "held out for validation" in
    # MICRECORD/Oct2026Diagrams/fig2_grid_order.svg. Edge points stay in training because the
    # model cannot be expected to extrapolate beyond the grid.
    val_positions: tuple = ((0.65, 0.6, 0.0), (0.9, 0.85, 0.0), (1.15, 0.35, 0.0),
                            (1.4, 0.85, 0.0), (1.65, 0.6, 0.0))
    # Oct 2026 5-fold CV: 1500 steps beat 4000 for 128x4 (1.061 vs 1.086 dB) and 256x6
    # (1.058 vs 1.102 dB): with 30 training points, longer training starts to memorize them.
    steps: int = 1500
    batch_points: int = 16384   # (position, mic, freq, time) queries per step
    lr: float = 5e-4
    weight_decay: float = 1e-4
    eval_every: int = 250
    checkpoint_file: str = os.path.join(_HERE, "data", "ir_field.pt")


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self):
        return asdict(self)
