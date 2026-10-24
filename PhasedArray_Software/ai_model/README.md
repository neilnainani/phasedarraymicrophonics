# Array-response model (phantom array)

Predicts what the microphone array (Mic2–Mic4) would record if it were placed at a
coordinate `(x, y, z)` in the room, for any source audio (e.g. a lecturer's voice).

```
position (x,y,z) ──► IRFieldNet ──► per-mic band-energy envelope ──► synthesized impulse response ──► ⊛ dry audio ──► predicted mic signals
```

## Quick start (from `PhasedArray_Software/`)

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt   # torch w/ CUDA: see pytorch.org
.venv/Scripts/python -m ai_model.prepare_dataset          # validate MICRECORD/Oct2026recordings and build data/ir_dataset.pt
.venv/Scripts/python -m ai_model.train                    # ~10 s on an RTX 4060
.venv/Scripts/python -m ai_model.render --pos 0.9 0.85 0 --source ../MICRECORD/dry_sweep.wav --out pred/
```

`prepare_dataset --check-only` only validates and writes `data/manifest.csv` and
`data/validation_report.txt`. Run it after every capture session. The session folder it reads
is `recordings_dir` in `config.py`.

## Why the model predicts impulse responses (not raw recordings)

Each grid take is a 3 s exponential sine sweep (20 Hz–20 kHz, `dry_sweep.wav`) recorded
by 3 mics. Deconvolving by the dry sweep gives each mic's **room impulse response (IR)**,
and `predicted IR ⊛ any audio` = what that mic would hear. This removes the playback offset
of each take (the sweep is started by hand, so it lands at a different time in every file),
and one predicted IR works for any source sound.

## Training data: October 2026 session

`MICRECORD/Oct2026recordings/`: **35 points on a 7 × 5 grid**, X = 0.4–1.9 m and
Y = 0.1–1.1 m at 0.25 m spacing, Z labelled 0. Each take has Mic2, Mic3 and Mic4 at 44.1 kHz.
Mic1 was dead and its files were deleted, so there is no playback loopback. The session plan
is in `MICRECORD/Oct2026Diagrams/`.

**Data checks (all 35 takes kept):**

| Check | Result |
|---|---|
| Files, sample rate, duration, clipping | All present and correct; loudest peak 0.27 of full scale |
| Sweep detected (IR peak-to-noise) | 53–77 dB (first run: 55–73 dB) |
| Sweep timing | Started 0.78–1.66 s after recording began in every take: none early, none cut off |
| Noise events *during* the sweep | None. Re-synthesizing each recording from its own IR leaves 33–38 dB in-band SNR, no 50 ms window below 23 dB |
| Duplicate files | None |
| Channel gains | Still unmatched: Mic2 −40.8, Mic3 −34.3, Mic4 −29.9 dB median |

**The first run (`MICRECORD/Grid_X1.15_*`, 23 points on one line) is not mixed in.** At
the three coordinates both sessions recorded, they differ by ~13 dB in band energy, and the
October IRs are 6–10 dB quieter. Points 0.25 m apart within October differ by only 1–2 dB.
That is a different room or setup (origin, levels, reverb), not the same field.

## Chosen parameters (all in `config.py`) and the evidence for each

Parameters were chosen by 5-fold cross-validation over the 10 interior points that are not
test points. The 5 test points were only used for the final score.

| Parameter | Value | Why |
|---|---|---|
| Model sample rate | 16 kHz | Speech application; recordings contain no sweep energy above ~9–10 kHz |
| Band | **100**–7500 Hz | Peak-to-noise per octave: 63 Hz 23 dB, 125 Hz 38 dB, 250 Hz 41 dB, 500 Hz 49 dB, 1–4 kHz 52–56 dB. The first run had only 1–4 dB below 500 Hz, so it was limited to 500 Hz; this session reaches voice fundamentals |
| IR length | 0.35 s (+5 ms pre-roll) | RT60 ≈ 0.35 s above 1 kHz, ~0.8 s at 125–250 Hz; each octave reaches its noise floor by 0.26–0.36 s |
| Target | log energy, 16 mel bands × 64 ms frames (6 frames) | See "target resolution" below |
| Network | 4-layer MLP, 128 wide, skip at layer 2, **60k params** | CV: 64×3 / 128×4 / 256×6 → 1.089 / 1.061 / 1.058 dB |
| Position encoding | Fourier features, 2 frequencies | CV: 0/1/2/3/4 freqs → 1.079 / 1.071 / 1.061 / 1.108 / 1.102 dB |
| Band/time encoding | 4 frequencies | Enough to address a 16×6 grid |
| Mic embedding | 8-dim learned, one per mic | Shares one network across mics |
| Loss | L1 on normalized log band energy | Robust to the few noisy cells |
| Training | AdamW, lr 5e-4, one-cycle, **1500 steps**, 16k queries/step; final model saved | CV: 1500 beat 4000 steps (1.061 vs 1.086 dB); longer training memorizes the 30 points |
| Test points | (0.65, 0.6), (0.9, 0.85), (1.15, 0.35), (1.4, 0.85), (1.65, 0.6) | The 5 interior points marked "held out" in `Oct2026Diagrams/fig2_grid_order.svg` |

### Target resolution

Fine detail of an IR changes randomly within ~0.1 m in a reverberant room, so it cannot be
predicted from position. The first run showed this on raw STFT bins: the network could not
beat the average of all positions. Re-checked on the October grid (leave-one-out over interior
points), 4-neighbour interpolation only beats the room average once the target is coarse:

| Target | Room average | 4-neighbour interpolation |
|---|---|---|
| 16 bands × 16 ms | 1.78 dB | 1.79 dB |
| 16 bands × 32 ms | 1.44 dB | 1.40 dB |
| **16 bands × 64 ms** | **1.24 dB** | **1.14 dB** |

Rendering recreates the random fine structure as shaped noise, which is standard for room
reverb.

## Current results (October 2026, 30 training / 5 test points)

| Predictor | Cross-validation (10 interior points) | Test (5 held-out points) |
|---|---|---|
| Average of training positions | 1.23 dB | 1.25 dB |
| Nearest training position | 1.18 dB | 1.00 dB |
| 4-neighbour interpolation | 1.14 dB | 1.00 dB |
| **IRFieldNet** | **1.06 dB** | **1.08 dB** (5 seeds: 1.078–1.090) |

Error = RMS difference in dB between predicted and measured band energy, over all bands and
frames within 60 dB of the peak, averaged over the 3 mics.

**The honest reading:** the network beats every baseline in cross-validation, but on the 5 test
points it trails 4-neighbour interpolation by 0.08 dB. That gap comes from one point:

| Test point (X, Y) | Network | 4-neighbour interpolation |
|---|---|---|
| 0.65, 0.60 | 1.00 dB | 0.99 dB |
| 0.90, 0.85 | 0.96 dB | 0.92 dB |
| **1.15, 0.35** | **1.39 dB** | **1.06 dB** |
| 1.40, 0.85 | 0.89 dB | 0.84 dB |
| 1.65, 0.60 | 1.17 dB | 1.17 dB |

At (1.15, 0.35) the measured level is ~1.2 dB below the session average; the network predicts
roughly average, smoothing over a dip that its four neighbours do capture. With 30 training
points the network is close to, but not yet clearly better than, interpolation. Its advantage
should grow with irregular or sparser grids, where simple interpolation has no neighbours to
lean on.

Rendering check: synthesized IRs match the predicted band energies to 0.02–0.03 dB, and the
rendered level at each test point is within ~1 dB of the measured level.

## What the model cannot do yet

* **Only X and Y are learned**, over X = 0.4–1.9 m and Y = 0.1–1.1 m. Z was constant, and any
  position outside that rectangle is extrapolation (`render.py` warns).
* **Exact inter-mic timing/phase is not modelled.** Rendered IRs have the right level,
  colouration and decay, but not the precise delays that delay-and-sum beamforming relies on.
  Without a playback loopback (Mic1 is dead), absolute arrival times are unknown, and a 0.25 m
  grid only samples phase finely below ~690 Hz.
* Below 100 Hz nothing is predicted.
* The model is specific to the October room and setup.

## Next data-collection steps (in priority order)

1. **Finish the grid.** 35 of the planned ~117 points are recorded. Extending it is the most
   direct way to make the network pull ahead of interpolation.
2. **Repeat takes** (2 extra at the 5 repeat positions in `fig2_grid_order.svg`). None were
   recorded, so measurement noise can't be separated from real variation, e.g. whether the
   dip at (1.15, 0.35) is real.
3. **Fix or replace the Mic1 input and record the playback loopback**, so the takes are synced
   and beamforming delays become learnable.
4. **Match channel gains** (Mic4 is still ~11 dB hotter than Mic2).
5. **Log geometry** per session: origin, speaker position, and each mic's offset and orientation.

## Files

| File | Purpose |
|---|---|
| `config.py` | Every parameter, with the measurement that justified it |
| `acoustics.py` | Sweep deconvolution, onset detection, IR cropping, quality metrics |
| `prepare_dataset.py` | Validates the grid recordings, writes manifest/report, builds the IR cache |
| `dataset.py` | Band-energy targets, position normalization, train/val split |
| `model.py` | `IRFieldNet` |
| `train.py` | Training + baselines; saves `data/ir_field.pt` |
| `render.py` | Position + dry audio → predicted per-mic audio and IRs |
