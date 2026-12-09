# Phased Array Microphonics: Guide for New Members (Spring 2027)

This guide is for whoever picks up the project next. The whole Fall 2026 team is leaving, so it
tries to answer every question you'd otherwise have asked us: what the project is, how every
part of the code works, how we recorded data, what works, what's broken, and what to do next.

Status as of December 2026, commit `f8f064bc` on `main`.

**If you read only one thing:** sections 1, 2 and 9. They tell you what the project is, what
works today, and what's broken.

## Contents

1. [The project in one page](#1-the-project-in-one-page)
2. [What works today (status at a glance)](#2-what-works-today-status-at-a-glance)
3. [Repository map](#3-repository-map)
4. [Setting up your computer](#4-setting-up-your-computer)
5. [Part A: the GUI app](#5-part-a-the-gui-app-mainwindowpy)
6. [Part B: the original delay-and-sum pipeline](#6-part-b-the-original-delay-and-sum-pipeline-pythonfiles)
7. [Part C: data collection, step by step](#7-part-c-data-collection-step-by-step)
8. [Part D: the AI model](#8-part-d-the-ai-model-ai_model)
9. [Known issues and gotchas](#9-known-issues-and-gotchas)
10. [Data inventory](#10-data-inventory-micrecord)
11. [Recommended next steps](#11-recommended-next-steps)
12. [Project history](#12-project-history)
13. [Glossary](#13-glossary)

---

## 1. The project in one page

**Goal:** amplify a lecturer or presenter in a large room *without* a handheld, lapel or headset
microphone. A fixed array of microphones does the listening instead.

**The core technique is delay-and-sum beamforming.** Sound from the speaker reaches each mic at a
slightly different time, because each mic is a different distance away. If you delay each mic's
signal so the speaker's sound lines up across all of them, then add them together:

- sound from the **speaker** adds up in step (constructive) and gets louder;
- sound from **other directions** arrives out of step and partly cancels.

The array therefore "points" at the speaker without anything physically moving.

```mermaid
flowchart LR
    S["Speaker<br/>(lecturer)"] -->|sound| M["Mic array<br/>(Mic2, Mic3, Mic4)"]
    M --> H["Hardware path<br/>PCB: preamps, analog delays,<br/>summing amp"]
    M --> I["Audio interface<br/>Behringer UMC404HD"]
    I --> SW["Software<br/>(this repo)"]
    SW --> A["Part B: delay-and-sum<br/>on recordings"]
    SW --> C["Part C: data collection<br/>(grid sweep recordings)"]
    C --> D["Part D: AI model<br/>predicts what the array<br/>hears at any position"]
```

The project has two halves:

- **Hardware** (not in this repository): a PCB that does delay-and-sum in analog. XLR mic inputs
  go to THAT1512 differential preamps (~64 dB gain). The signals are delayed by SSI2100
  bucket-brigade delay chips clocked by a Raspberry Pi Pico, then summed by a summing amplifier,
  running on ±15 V supplies. The design is described in the Spring 2026 final report
  (`PAM_Final_Report.docx`) and was due to be assembled and tested in Fall 2026. Ask the faculty
  partner where the design files live.
- **Software** (this repository): three parts.
  - **Part B**, an original Python delay-and-sum pipeline that works on recordings.
  - **Part C**, the data-collection scripts.
  - **Part D**, an AI "phantom array" model that predicts what the array would record if placed
    at any coordinate in a room, so placements can be explored without re-recording everywhere.
  - A Qt GUI (**Part A**) sits on top of the older pieces.

---

## 2. What works today (status at a glance)

| Component | Where | Status |
|---|---|---|
| Data collection (`capture.sh` + `collect_dataset_point.py`) | `PhasedArray_Software/` | **Works.** Used for the October 2026 session |
| Data validation and training-set builder | `PhasedArray_Software/ai_model/prepare_dataset.py` | **Works** |
| AI model training | `ai_model/train.py` | **Works**, ~10 s on a laptop GPU |
| AI model inference (predict audio at a position) | `ai_model/render.py` | **Works** |
| GUI app (`mainwindow.py`) | `PhasedArray_Software/` | **Partly works.** Opens, saves settings, launches the live recorder; PySide6 must be installed separately |
| Live recorder with monitoring (`wavCollection.py`) | `pythonfiles/` | **Works standalone** (interactive terminal prompts), saves to `./output/` |
| Delay-and-sum pipeline (`system.py`) | `pythonfiles/` | **Broken as committed.** Calls a function that doesn't exist and uses the wrong sample rate (see section 9) |
| Old AI model (`simulate_mic.py`, `MicSimNet`) | `pythonfiles/` | **Broken, superseded** by `ai_model/` |
| GUI "AI Phantom Mics" menu | GUI + `system.py` | **Not functional**; still wired to the old `MicSimNet` |
| Hardware PCB | not in this repo | Designed; assembly and testing were planned for Fall 2026 |

---

## 3. Repository map

```
phasedarraymicrophonics/
├── READMESpring27NewMembers.md      <- this guide
├── README.md                        (one line, out of date)
├── PROJECT_DOCUMENTATION.txt        older technical notes on Part B (mostly accurate for pythonfiles/)
├── .gitignore                       ignores /venv/, .venv/, __pycache__/
├── docs/spring27/                   figures for this guide + make_figures.py to regenerate them
│
├── MICRECORD/                       ALL DATA lives here (section 10)
│   ├── dry_sweep.wav                the test signal played during data collection
│   ├── Oct2026recordings/           October 2026 grid session: 35 points, training data for Part D
│   ├── Oct2026Diagrams/             six SVG figures used to plan and run the October session
│   ├── Grid_X1.15_Y*_Z0.87/         first grid session (Spring 2026): 23 points on one line
│   ├── 10321800 ... 11333500/       older Part B sessions (numbered codes) + RecordingDatabase.txt
│   └── RecordingDatabase.txt        geometry for the numbered sessions
│
└── PhasedArray_Software/            ALL CODE lives here
    ├── mainwindow.py                Part A: the GUI (PySide6)
    ├── form.ui / ui_form.py         GUI layout (Qt Designer file + generated Python)
    ├── recorder.pyproject           Qt Creator project file
    ├── capture.sh                   Part C: record one grid point (entry point)
    ├── collect_dataset_point.py     Part C: talks to the audio interface, writes the WAVs
    ├── requirements.txt             Python packages (PySide6 missing; see section 4)
    ├── pythonfiles/                 Part B: original delay-and-sum pipeline + old AI attempt
    │   ├── system.py                main script (orchestrates the others)
    │   ├── distanceCalc.py          geometry: mic-to-target distances and sample delays
    │   ├── conversion.py            WAV <-> numpy
    │   ├── figureCreate.py          matplotlib figures
    │   ├── generateCode.py          session codes + folder creation
    │   ├── wavCollection.py         interactive multi-channel recorder with live monitoring
    │   ├── dataloader.py            loads a session's WAVs as spectrograms (for MicSimNet)
    │   ├── simulate_mic.py          MicSimNet (old, broken, superseded)
    │   ├── ai_mic_util.py           helpers for the GUI's phantom-mic feature
    │   ├── ai_mic_dialog.py         GUI dialog for phantom-mic positions
    │   └── tempCodeRunnerFile.py    leftover editor scratch file (lists audio devices)
    └── ai_model/                    Part D: the current AI model
        ├── README.md                design rationale and results (detailed)
        ├── config.py                every setting, with the evidence for it
        ├── acoustics.py             sweep -> impulse response signal processing
        ├── prepare_dataset.py       validate recordings, build training set
        ├── dataset.py               training targets, normalization, splits
        ├── model.py                 IRFieldNet (the neural network)
        ├── train.py                 training + baselines
        ├── render.py                position + audio -> predicted mic audio
        └── data/                    manifest.csv, validation_report.txt (+ ignored .pt files)
```

---

## 4. Setting up your computer

Everything below was done on Windows 11 with an NVIDIA RTX 4060 laptop GPU. Commands assume
**Git Bash** for `.sh` scripts and either shell for Python.

1. **Clone the repo** and open `phasedarraymicrophonics/`.
2. **Install Python 3.12** (python.org or `winget install Python.Python.3.12`).
3. **Create the project environment** inside `PhasedArray_Software/`:
   ```bash
   cd PhasedArray_Software
   python -m venv .venv
   .venv/Scripts/python -m pip install --upgrade pip
   .venv/Scripts/python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
   .venv/Scripts/python -m pip install -r requirements.txt
   ```
   Without an NVIDIA GPU, install plain `torch torchaudio`. Training then runs on the CPU and is
   still fast.
4. **For the GUI only:** `.venv/Scripts/python -m pip install PySide6`. It isn't listed in
   `requirements.txt`.
5. **For recording only:** install the Behringer UMC404HD driver (it provides the ASIO device
   the capture script prefers). Close any other program using the interface, such as a DAW or
   a browser tab, or ASIO will refuse to open.
6. **`capture.sh` calls `python3`.** On Windows that name often points at the Microsoft Store
   stub, not a real Python. Before recording, check:
   ```bash
   python3 -c "import sounddevice, soundfile; print(sounddevice.query_devices())"
   ```
   If it fails, make `python3` resolve to an interpreter that has those packages (for example
   `alias python3="$(pwd)/.venv/Scripts/python.exe"` in Git Bash, run from `PhasedArray_Software/`).

**Git warnings:**

- `.venv/` and `__pycache__/` are ignored. Never commit the environment: it's ~29,000 files and
  several GB, and PyTorch files exceed GitHub's 100 MB limit. This happened once in Fall 2026,
  and the push timed out (HTTP 408).
- Recordings *are* committed (each take is about 1.3 MB). If a large data push times out, run
  `git config http.postBuffer 524288000` and push again.
- The AI model's `.pt` files are ignored on purpose; rebuild them with the two commands in
  section 8.

---

## 5. Part A: the GUI app (`mainwindow.py`)

Run from inside `PhasedArray_Software/`: `.venv/Scripts/python mainwindow.py`. It's a PySide6
(Qt) window whose layout lives in `form.ui`. Edit that in Qt Designer or Qt Creator
(`recorder.pyproject`), then regenerate `ui_form.py` with `pyside6-uic form.ui -o ui_form.py`.

```mermaid
flowchart TD
    W["Main window"] --> F["SAD / SOD / Total Spread / Mic Count<br/>text fields"]
    W --> T["Type dropdown<br/>VOICE / TONE / BACKGROUND"]
    W --> N["Noise dropdown<br/>VOICE / TONE / BACKGROUND /<br/>VOICE + BACKGROUND"]
    W --> SV["Save button"] --> SS["save_settings():<br/>stores values, logs them"]
    W --> R["Record button"] --> RL["record_live():<br/>launches pythonfiles/wavCollection.py"]
    W --> L["File list + Refresh / Delete"] --> PF["lists *.py in pythonfiles/"]
    W --> M1["Menu: import .py"] --> CP["copies a script into pythonfiles/"]
    W --> M2["Menu: AI Phantom Mics"] --> DL["ai_mic_dialog.py:<br/>up to 10 phantom (x,y,z) positions"]
    RS["run_script():<br/>runs a selected script with the saved<br/>settings + AI config as arguments"]
    RS -.->|NOT connected to any button| W
```

What each control does:

- **SAD, SOD, Total Spread, Mic Count:** the geometry inputs for Part B (see section 6).
  `save_settings()` parses them with `int()`, so **decimals crash it**.
- **Type / Noise:** labels describing the recording; they only affect Part B's session code.
- **Record:** launches `wavCollection.py`, an interactive terminal recorder. It builds the path
  `PhasedArray_Software/pythonfiles/wavCollection.py` relative to the *current folder*, which
  only works if you started the GUI from the **repo root**. The file list, however, assumes you
  started from **`PhasedArray_Software/`**. Pick one and fix the other (section 9).
- **AI Phantom Mics menu:** enable it, then enter phantom mic positions. They're stored as JSON
  and meant to be passed to `system.py` as its 7th argument. `run_script()`, which would do that,
  isn't connected to any button, so this feature currently does nothing.

---

## 6. Part B: the original delay-and-sum pipeline (`pythonfiles/`)

This is the project's first software system (2023–2025, authors in the file headers and section 12). It takes
recordings from a line of evenly spaced mics, computes each mic's delay to a target position,
shifts the signals, sums them, and saves the result with plots. **As committed, `system.py`
doesn't run end to end** (see the end of this section), but the math and structure are sound
and worth reviving.

### Geometry

![Delay-and-sum geometry](docs/spring27/fig_delay_and_sum_geometry.png)

- Mics sit on a straight line, evenly spaced: mic *i* is at `x_i = i × TOTALSPREAD / (MIC_COUNT − 1)`.
- The target is at **SOD** along the line (measured from Mic 1) and **SAD** perpendicular to it.
- Distance: `d_i = sqrt((SOD − x_i)² + SAD²)` (`distanceCalc.calcDistance`).
- Delay in samples: `round(d_max/343 × FS) − round(d_i/343 × FS)` (`distanceCalc.calcSample`).
  The farthest mic gets 0, closer mics get more leading zeros, so all signals line up.

### Flow of `system.py`

```mermaid
flowchart TD
    A["Command line:<br/>SAD SOD MIC_COUNT TOTALSPREAD TYPE NOISE, optional AI JSON"] --> B["generateCode.generate():<br/>session CODE + MICRECORD/CODE/ FIGS, INDIV, SUM"]
    B --> C["figureCreate.generateDiagram():<br/>array/target sketch"]
    C --> D["wavCollection.recordAudio()<br/>(does not exist: see below)"]
    D --> E["distanceCalc: distances, then sample delays"]
    E --> F["conversion.convertWavCSV():<br/>load INDIV/MicN_CODE.wav"]
    F --> G{"AI phantom mics<br/>enabled?"}
    G -- yes --> H["MicSimNet (untrained, crashes)"]
    G -- no --> I["prepend zeros (delays), pad, sum"]
    H --> I
    I --> J["figureCreate: multi_, FinalSummation_, Overlap_ PNGs"]
    J --> K["conversion.convertCSVWav():<br/>SUM/FinalAudio_CODE.wav"]
```

### Modules

| File | What it does |
|---|---|
| `system.py` | Orchestrates the flow above. `SAMRATE` is hard-coded to **44000** |
| `distanceCalc.py` | `calcDistance(TOTAL_SPREAD, MIC_COUNT, SOD, SAD)` returns distances; `calcSample(distances, FS, MAX_INDEX)` returns delays in samples. Speed of sound 343 m/s |
| `conversion.py` | `convertWavCSV(path, FS)` reads a mono WAV into numpy (exits if stereo or the rate differs); `convertCSVWav(path, data, FS)` writes int16. Despite the names, no CSVs are involved |
| `generateCode.py` | Builds the session code `RECORDNUM + MIC_COUNT + SOURCES + TYPENUM + NOISENUM` (TONE=1, VOICE=3, BACKGROUND=5, VOICE+BACKGROUND=8, NONE=0) and creates `MICRECORD/<code>/FIGS, INDIV, SUM` |
| `figureCreate.py` | Four matplotlib figures per session (beige style): array diagram, all mic waveforms, summed waveform, summed vs closest mic |
| `wavCollection.py` | Standalone interactive recorder: pick input and output device, pick a mic to monitor live, records 10 s, saves `./output/All_Mics_test_recording.wav` and `Mic{n}_test_recording.wav` |
| `dataloader.py` | `curr_session_mics(code)`: loads a session's mic WAVs as spectrograms (input for MicSimNet) |
| `simulate_mic.py` | `MicSimNet`, the first AI attempt: spectrogram in, spectrogram out. Never trained; crashes on construction |
| `ai_mic_util.py` | Reads the GUI's AI config JSON; Griffin-Lim spectrogram-to-audio; phantom-mic distance |

### Why `system.py` doesn't run, and how to fix it

1. It calls `wc.recordAudio(CODE, FS, MIC_COUNT)`, but `wavCollection.py` only has
   `record_audio()`, which takes no arguments and saves to `./output/`. **Fix:** remove the
   recording call and point the script at existing WAVs, or write a `recordAudio(code, fs, n)`
   that saves to `MICRECORD/<code>/INDIV/`.
2. `SAMRATE` is 44000; every recording is 44100 Hz. `convertWavCSV` then exits, and its error
   message itself crashes (it concatenates numbers to strings). **Fix:** set 44100.
3. It always calls `curr_session_mics()` and imports `MicSimNet`, which pulls in torch for
   nothing. **Fix:** remove the MicSimNet path or replace it with `ai_model` (section 11).

The numbered sessions in `MICRECORD/` (for example `10321800`) were produced by an earlier
working version, so you can see what the outputs look like. Their geometry is in
`MICRECORD/RecordingDatabase.txt` (SAD, SOD, sample rate, mic count, total spread; distances in
metres). Note the old code format doesn't match today's `generateCode.py` exactly.

---

## 7. Part C: data collection, step by step

The AI model learns from **sweep recordings at many positions in a room**. This section is the
exact process we used in October 2026. The SVG figures are the ones we printed and used on the
day; they live in `MICRECORD/Oct2026Diagrams/`.

### What one recording ("take") is

A loudspeaker at a fixed spot plays `MICRECORD/dry_sweep.wav`: a **3-second exponential sine
sweep from 20 Hz to 20 kHz**. The mic array stands at one taped grid mark, and all channels are
recorded for 5 seconds. Then the array moves to the next mark. Because the sweep is known
exactly, the software can later divide it back out and recover the room's impulse response at
that spot (section 8).

### Equipment

- Mic array (Mic2, Mic3, Mic4) on a stand, XLR cables with slack for the far corner
- Behringer **UMC404HD** audio interface (4 inputs) + USB cable
- Loudspeaker on a stand + a playback device (phone or laptop) with `dry_sweep.wav`
- Laptop with the repo and Python set up (section 4)
- Tape measure, painter's tape, marker; printed figures and a log sheet
- Optional but recommended: a Y-splitter cable to feed the playback into **input 1** (see
  "Signal chain")

### Signal chain

![Signal chain](MICRECORD/Oct2026Diagrams/fig3_signal_chain.svg)

- **Inputs 2–4** carry Mic2–Mic4. The file `MicN_...wav` is interface input N.
- **Input 1** was meant to record the sweep exactly as played (a "loopback"), which would put
  playback and mics on one timeline and make true arrival times measurable. **In October the
  Mic1 input was dead**, so those files were deleted and no loopback exists. Fixing this is a
  top priority (section 11).
- Turn phantom power (48 V) **off** for a loopback channel; use a DI box if 48 V is global.

### Room setup

![Room layout](MICRECORD/Oct2026Diagrams/fig1_room_layout.svg)

1. **Pick an origin** you can find again (a room corner), photograph it with the tape in frame,
   and define X and Y along two walls.
2. **Place the speaker** outside the grid, where a lecturer would stand. Tape its footprint and
   lock the playback volume for the whole session.
3. **Tape the grid marks**, every 0.25 m, each labelled with its (X, Y).
4. **Fix the array's heading:** move the stand between marks, never rotate it.

![Stand placement](MICRECORD/Oct2026Diagrams/fig5_stand_placement.svg)

5. **Gains:** ideally put all three mics side by side, play the sweep, and match their gains
   within ~1 dB, then tape the knobs. (Not done in October: Mic4 records ~11 dB hotter than Mic2.)
6. **Noise:** HVAC off if allowed, doors closed, phones silent, all audio gear on one power strip.

### Grid and recording order

![Grid order](MICRECORD/Oct2026Diagrams/fig2_grid_order.svg)

The October grid: **X = 0.4–1.9 m and Y = 0.1–1.1 m at 0.25 m spacing (7 × 5 = 35 points)**,
recorded in a snake order column by column. Circled points are the **held-out test points**
the AI model never trains on. Blue points were planned for repeat takes (not recorded).

### What happens in one take

![Take timeline](MICRECORD/Oct2026Diagrams/fig4_take_timeline.svg)

```mermaid
sequenceDiagram
    participant Op as Operator
    participant SH as capture.sh
    participant PY as collect_dataset_point.py
    participant IF as UMC404HD
    participant PB as Playback person
    Op->>SH: ./capture.sh 0.9 0.85 0
    SH->>SH: create MICRECORD/Oct2026recordings/Grid_X0.9_Y0.85_Z0/{INDIV,SUM,FIGS}
    SH->>PY: python3 collect_dataset_point.py --code ... --duration 5 --countdown 3
    PY->>IF: pick device ("UMC ASIO" first, then "IN 1-4 (BEHRINGER UMC")
    PY->>Op: countdown 3... 2... 1...
    PY->>IF: start 4-channel recording (44.1 kHz)
    PY->>PB: prints the RECORDING cue ("Press play now")
    PB->>PB: press play on dry_sweep.wav (within ~1 s)
    IF-->>PY: 5 s of audio, 4 channels
    PY->>Op: "Saved Mic1..Mic4 (peak 0.xx)" + warning if a channel is silent
```

The cue is printed **only after** the input stream is running. Python takes 1–2 s to start on
Windows, and an earlier version printed the cue too early, so in the first session sweeps
started up to 0.7 s *before* recording. Pressing play at the cue puts the sweep 0.8–1.7 s into
the file; it must finish within the 5 s window (about 1.5 s of slack).

### The full per-point routine

![Take flow](MICRECORD/Oct2026Diagrams/fig6_take_flow.svg)

1. **Place:** stand on the mark, heading and height checked.
2. **Clear:** everyone on their taped spot, out of the speaker-to-array path, silent.
3. **Run** from `PhasedArray_Software/` in Git Bash, typing coordinates *exactly* as on the grid
   map (`0.4` not `.4`, `1.6` not `1.60`; the folder name is built from what you type):
   ```bash
   ./capture.sh 0.9 0.85 0
   ```
   Optional 4th and 5th arguments set the duration and countdown (defaults 5 s and 3 s).
4. **Play** the sweep at the cue.
5. **Check** the printed peaks: below 1.00, and no "silent" warnings for Mic2–4.
6. **Log** the time, X, Y, take number and any noise (cough, door, footsteps).
7. **Redo** immediately if anything was audible: re-running the same coordinates overwrites
   the folder.
8. **After each column**, validate (next subsection) and listen to one take on headphones.

**Repeat takes:** re-running a coordinate overwrites it. After a repeat, immediately rename its
folder to `Repeat_X..._Y..._Z..._r2`; the pipeline ignores `Repeat_` folders.

**Changing session folder:** the destination folder name (`Oct2026recordings`) is set in
**three places** that must match: `RECORDINGS_FOLDER` in `capture.sh`, `RECORDINGS_FOLDER` in
`collect_dataset_point.py`, and `recordings_dir` in `ai_model/config.py`. Use a new folder per
session (for example `Feb2027recordings`), because different setups must not be mixed (section 8).

### Validate during the session

From `PhasedArray_Software/`:

```bash
.venv/Scripts/python -m ai_model.prepare_dataset --check-only
```

It prints one line per take and writes `ai_model/data/validation_report.txt` and `manifest.csv`.

| You see | Meaning | Action |
|---|---|---|
| `ok` | All good | none |
| `warn` ... "unexpected files ignored: Mic1..." | A loopback file exists; the pipeline doesn't use it yet | none |
| `FAIL` ... "Mic? missing" | A channel didn't save | check cable, redo |
| `FAIL` ... "only N dB above noise" | Sweep not captured (play not pressed, speaker off) | redo |
| `FAIL` ... "sweep band ... outside the recording" | Play pressed too late | redo, press sooner |
| `warn` ... "playback started N ms before recording" | Play pressed before the cue | redo |
| `warn` ... "clips" | A mic hit full scale | lower that gain, re-tape, redo the column |

Healthy October takes showed an onset of +0.8 to +1.7 s and a peak-to-noise of 53–77 dB.

### What actually happened in October 2026 (deviations from the plan)

- 35 of a planned ~117 points were recorded (the 7 × 5 area above).
- **Z was typed as `0`**, so folders are `..._Z0` (the figures say 0.87). Height was constant;
  the model ignores constant axes.
- Mic1 was dead, so there's no loopback and therefore no absolute timing.
- No repeat takes, no gain matching, and no geometry file (speaker and mic positions) were
  recorded.
- Data quality was nevertheless very good: all 35 takes passed (section 8).

---

## 8. Part D: the AI model (`ai_model/`)

**What it does:** given an array position `(x, y, z)`, it predicts what Mic2, Mic3 and Mic4
would record there for *any* source sound. `ai_model/README.md` has the full evidence for every
choice; this section explains how it works.

### The big idea: predict the room, not the audio

Instead of predicting audio directly, the model predicts each mic's **impulse response (IR)**:
the room's acoustic fingerprint between the speaker and that mic (direct sound, reflections,
decay). Convolving any clean audio with an IR gives what that mic would record. This makes one
prediction work for any sound. It also sidesteps the playback timing problem, because
extracting the IR removes each take's offset.

```mermaid
flowchart LR
    subgraph prep["prepare_dataset.py (once per data change)"]
        R["35 takes x 3 mics<br/>WAV, 44.1 kHz"] --> V["validate"] --> DC["deconvolve with<br/>dry_sweep.wav"] --> ON["find onset,<br/>crop 0.35 s,<br/>resample 16 kHz"] --> C[("data/ir_dataset.pt<br/>[35, 3, 5600]")]
    end
    subgraph trn["train.py"]
        FT["16 mel bands x 6 frames<br/>log energy"] --> NET["IRFieldNet<br/>60k params"] --> CK[("data/ir_field.pt")]
    end
    subgraph rnd["render.py"]
        Q["position (x,y,z)<br/>+ clean audio"] --> CK2["query IRFieldNet"] --> SY["synthesize IR<br/>(shaped noise)"] --> CV["convolve"] --> O["Mic2/3/4_Pred_*.wav"]
    end
    C --> FT
    CK --> CK2
```

### Step 1: recording to impulse response (`acoustics.py`, `prepare_dataset.py`)

![From recording to training target](docs/spring27/fig_recording_to_target.png)

1. **Validate** each take (the table in section 7).
2. **Deconvolve:** divide the recording's spectrum by the sweep's spectrum,
   `H = Y·X* / (|X|² + 1e-4·max|X|²)`. The small regularization term stops frequencies the sweep
   barely covers from amplifying noise. Only 100–7500 Hz is kept (with smooth edges).
3. **Find the onset:** sum the three mics' energy, find the peak, and step back to the first point
   within 20 dB of it. One onset per take keeps the relative timing between mics.
4. **Crop** 0.35 s starting 5 ms before the onset, and **resample** to 16 kHz.
5. Save everything to `data/ir_dataset.pt` (35 positions × 3 mics × 5,600 samples).

### Step 2: the training target (`dataset.py`)

Each IR becomes a **16 × 6 grid of log energies**: 16 mel-spaced frequency bands from 100 to
7500 Hz, over 6 time frames 64 ms apart (panel 3 above). **Why so coarse?** In a reverberant
room, the fine detail of an IR changes randomly every ~10 cm, so it can't be predicted from
position. A first version that predicted fine spectrograms couldn't even beat "predict the
room average". At 16 bands × 64 ms, the data has real, smooth spatial structure. The fine
detail is recreated as shaped noise when rendering, which sounds the same.

### Step 3: the network (`model.py`)

`IRFieldNet` is a **neural field**: it's asked one cell at a time, "at this position, for this
mic, in this band, at this time frame, what is the log energy?"

```mermaid
flowchart LR
    P["position (x,y,z)<br/>scaled to about [-1,1]"] --> PE["Fourier features<br/>2 frequencies<br/>(15 numbers)"]
    BT["(band, frame)<br/>scaled to [-1,1]"] --> TE["Fourier features<br/>4 frequencies<br/>(18 numbers)"]
    MI["mic id<br/>(2, 3 or 4)"] --> EM["learned embedding<br/>(8 numbers)"]
    PE --> CAT["41 inputs"]
    TE --> CAT
    EM --> CAT
    CAT --> L1["Linear 128 + SiLU"] --> L2["Linear 128 + SiLU"] --> L3["concat inputs again,<br/>Linear 128 + SiLU"] --> L4["Linear 128 + SiLU"] --> OUT["1 number:<br/>log energy"]
```

- **Fourier features** (sines and cosines of the inputs) let a small network represent detail.
  Position uses only 2 frequencies, because the data supports smooth spatial variation.
- One network serves all three mics; the embedding tells them apart.
- 60,313 parameters in total.

### Step 4: training (`train.py`)

| Setting | Value |
|---|---|
| Training / test points | 30 / 5 (test points from `fig2_grid_order.svg`, set in `config.py`) |
| Loss | L1 (mean absolute error) on standardized log energy |
| Optimizer | AdamW, learning rate 5e-4, weight decay 1e-4, one-cycle schedule |
| Steps | 1,500 batches of 16,384 random cells (~7 s on an RTX 4060) |
| Saved | the final model (not "best on test", which would leak test data) |

It also scores three **non-learned baselines** on the same test points. The network is only
worth using if it beats them:
- the room average
- the nearest recorded point
- interpolation from the 4 nearest points

### Step 5: rendering (`render.py`)

1. Ask the network for the 16 × 6 grid for each mic at the requested position.
2. Build an IR with exactly that energy pattern from random-phase noise. An 8-pass correction
   makes it match to ~0.03 dB.
3. Convolve the clean audio with each IR, and scale all mics together so level differences are
   kept.
4. Write `Mic{n}_Pred_X.._Y.._Z...wav` (16 kHz) and the IRs (`.npy`). It warns if the position is
   outside the trained area.

### How to run everything

From `PhasedArray_Software/`:

```bash
.venv/Scripts/python -m ai_model.prepare_dataset          # validate + build data/ir_dataset.pt
.venv/Scripts/python -m ai_model.train                    # train, print baselines + test score
.venv/Scripts/python -m ai_model.render --pos 0.9 0.85 0 --source ../MICRECORD/dry_sweep.wav --out pred/
```

`--source` can be any mono or stereo WAV, such as a recording of someone talking.

### How well it works (October 2026 data)

![Measured vs predicted level over the October grid](docs/spring27/fig_oct_grid_measured_vs_predicted.png)

The left panel shows measured levels; the right shows the model queried continuously across the
area. It reproduces the main pattern: louder toward Y = 1.1 m, quieter toward the lower right.

| Method | Cross-validation (10 interior points) | Test (5 held-out points) |
|---|---|---|
| Room average | 1.23 dB | 1.25 dB |
| Nearest recorded point | 1.18 dB | 1.00 dB |
| Interpolation from 4 nearest points | 1.14 dB | **1.00 dB** |
| **IRFieldNet** | **1.06 dB** | 1.08 dB |

Error = average dB difference between predicted and measured band energy (lower is better;
~1 dB is about the smallest loudness change people notice). **Honest summary:** the network
beats every baseline in cross-validation, and on the test points it ties interpolation at four
of five. The one miss is (1.15, 0.35), a real local dip ~1.2 dB below average that the network
smooths over. More data is the main way to improve this.

### How to use new data (checklist)

1. Record into a **new** session folder (and update the three folder settings, section 7).
2. Set `recordings_dir` in `ai_model/config.py` to that folder.
3. Set `val_positions` in `config.py` to that session's held-out points (interior points only).
4. Run `prepare_dataset`, read the report, then `train`.
5. If the grid changed a lot, re-tune: compare a few values of `pos_freqs`, `hidden`/`layers` and
   `steps` with cross-validation on non-test points, as documented in `config.py`
   comments. The sweep scripts weren't committed; the method is described in
   `ai_model/README.md`.
6. Regenerate this guide's figures: from `PhasedArray_Software/`, run
   `PYTHONPATH=. .venv/Scripts/python ../docs/spring27/make_figures.py ../docs/spring27`.

**Don't mix sessions recorded with different setups.** The first-run line (`MICRECORD/Grid_X1.15_*`)
differs from October by ~13 dB at the same coordinates, which means a different room or setup.
Only merge sessions if they agree at a few shared check points.

### Limitations

- Only predicts inside X = 0.4–1.9 m, Y = 0.1–1.1 m, at one height, in one room.
- **No precise mic-to-mic timing.** The level, tone and decay are right, but not the exact delays
  that beamforming needs. That requires the Mic1 loopback (synced recordings) and logged geometry.
- Nothing below 100 Hz.

---

## 9. Known issues and gotchas

| # | Issue | Where | Fix |
|---|---|---|---|
| 1 | `system.py` calls `wc.recordAudio(...)`, which doesn't exist | `pythonfiles/system.py` | Section 6 |
| 2 | `system.py` sample rate is 44000; files are 44100 | `pythonfiles/system.py` | Set 44100 |
| 3 | `conversion.py` error message crashes (string + int) | `pythonfiles/conversion.py` | Use an f-string |
| 4 | `MicSimNet.__init__` uses undefined `num_output_mics` | `pythonfiles/simulate_mic.py` | Retire it; use `ai_model` |
| 5 | GUI "AI Phantom Mics" does nothing (`run_script` not wired) | `mainwindow.py` | Connect to `ai_model.render` |
| 6 | GUI Record path assumes the repo root; file list assumes `PhasedArray_Software/` | `mainwindow.py` | Build paths from `__file__` |
| 7 | GUI settings use `int()`, so decimals crash | `mainwindow.py` `save_settings` | Use `float()` |
| 8 | PySide6 missing from requirements | `requirements.txt` | Add it |
| 9 | `capture.sh` calls `python3` (often the Windows Store stub) | `capture.sh` | Section 4, step 6 |
| 10 | Session folder name set in 3 places | `capture.sh`, `collect_dataset_point.py`, `ai_model/config.py` | Keep in sync (or centralize) |
| 11 | Re-running a coordinate overwrites its take | `capture.sh` | Rename repeats right away |
| 12 | Mic1 input dead, so no playback loopback | hardware | Repair or replace (section 11) |
| 13 | Channel gains unmatched (Mic4 ~11 dB hotter than Mic2) | hardware setup | Match before recording |
| 14 | `wavCollection.py` saves to `./output/`, not `MICRECORD/` | `pythonfiles/wavCollection.py` | Fine for testing; don't use for datasets |
| 15 | `README.md` and parts of `PROJECT_DOCUMENTATION.txt` are out of date | repo root | Trust this guide and the code |

---

## 10. Data inventory (`MICRECORD/`)

| Data | What | Used by | Notes |
|---|---|---|---|
| `dry_sweep.wav` | 3 s exponential sine sweep, 20 Hz–20 kHz, 44.1 kHz mono | Part C playback, Part D deconvolution | **Do not change it**; the model depends on it |
| `Oct2026recordings/` (35 folders) | Grid X 0.4–1.9, Y 0.1–1.1 m, 0.25 m, Z = 0; Mic2–4, 5 s, 44.1 kHz 16-bit | Part D training | Current dataset; all takes validated |
| `Oct2026Diagrams/` | Six planning SVGs (layout, grid order, signal chain, timing, placement, flow) | People | Used in section 7 |
| `Grid_X1.15_Y*_Z0.87/` (23 folders) | First run: one line, Y 0.1–2.3 m, Mic2–4, unsynced | Not used | Different setup from October (~13 dB apart) |
| `10321800` ... `11333500` | Part B sessions: `INDIV/` mic WAVs (32-bit, ~6.6 s), `SUM/FinalAudio`, `FIGS/` | Part B | Geometry in `RecordingDatabase.txt` |

Folder layout for a grid take: `MICRECORD/<session>/Grid_X{x}_Y{y}_Z{z}/INDIV/Mic{n}_Grid_X{x}_Y{y}_Z{z}.wav`.
`capture.sh` also creates empty `SUM/` and `FIGS/` folders, which git doesn't store.

---

## 11. Recommended next steps

In priority order.

**Data (the biggest lever)**

1. **Repair or replace the Mic1 input** and record the playback through a Y-splitter (loopback).
   This makes takes synced and lets the model learn the timing beamforming needs.
2. **Record a larger grid** over the area a lecturer actually uses (the October plan was
   ~117 points at 0.25 m spacing). Use a new session folder.
3. **Record repeat takes** at about 5 positions to measure how much two identical recordings
   differ; that's the best error any model can reach.
4. **Match channel gains** and **log the geometry** in a file per session: origin, speaker
   position and facing, and each mic's position and orientation.

**Software**

5. **Fix Part B** (issues 1–3) so delay-and-sum runs on recordings again. It's the core of the
   project and the easiest way to hear the array working.
6. **Connect Part D to the GUI:** replace the `MicSimNet` path with `ai_model.render`. The new
   model predicts the *whole array* at a position, not one extra mic, so the phantom-mic dialog
   needs rethinking.
7. **Add delay prediction** once synced data exists: compute each mic's direct-path delay from
   geometry (distance / 343 m/s) and learn a correction. That turns the model into a real
   beamforming simulator.
8. If the network still only ties interpolation on bigger data, try a **hybrid**: start from
   neighbour interpolation and learn a correction.
9. **Hardware:** assemble and test the PCB, then compare its summed output with Part B's
   software summation on the same recordings.

---

## 12. Project history

| When | What |
|---|---|
| Sep 2023 – Apr 2024 | Part B written: delay and distance math, WAV conversion, figures, session codes and folders (Kyle Gruen, Ibrahim Shabani, Noah Welenteychik, Yumna Rizvi) |
| Oct 2024 – Apr 2025 | Part B refinements and recordings (numbered sessions); first GUI commit (Nov 2024, Joe Do) |
| Oct – Nov 2025 | GUI rework with phantom-mic settings; first AI attempt (`MicSimNet`, dataloader) by Joe Do and Neil Nainani |
| Spring 2026 | PCB design; data pipeline and manifest; first grid session (23 points on one line, Apr 2026); final report and poster (team: Jisu Lee, Jaasum Kaur Suri, Neil Nainani, Liam Albert; faculty partner Dr. David Gray) |
| Sep 2026 | Data analysis; `ai_model/` built: IR-based targets, IRFieldNet, validation and baselines |
| Oct 2026 | Capture scripts fixed (cue timing, ASIO device selection, session folders); 35-point 2-D grid recorded; model retrained on it (commit `f8f064bc`) |
| Dec 2026 | Team departs; this guide written |

---

## 13. Glossary

| Term | Meaning |
|---|---|
| **Delay-and-sum beamforming** | Delay each mic so the target's sound lines up, then add; boosts the target, reduces everything else |
| **SAD / SOD** | Part B geometry: target's distance perpendicular to the array line / along it from Mic 1 |
| **Take** | One 5 s recording at one grid point |
| **Exponential sine sweep** | A tone gliding from 20 Hz to 20 kHz; lets you measure a room's response |
| **Impulse response (IR)** | How a room transforms sound between two points; convolving audio with it gives what a mic records |
| **Deconvolution** | Dividing out the known sweep to recover the IR |
| **Loopback** | Recording the playback signal itself on a spare input, so mics and playback share one timeline |
| **Onset** | Where the IR starts in a take |
| **Peak-to-noise (PNR)** | How far the IR stands above its noise floor (dB); above 30 dB is acceptable, ours were 53–77 dB |
| **RT60** | Time for sound to decay by 60 dB; how echoey a room is (October room: ~0.35 s above 1 kHz) |
| **Mel bands** | Frequency bands spaced like human hearing |
| **Neural field** | A network that maps coordinates to values and is queried point by point |
| **Fourier features** | Sines and cosines of the inputs, which let a small network represent detail |
| **Cross-validation** | Repeatedly holding out part of the training data to choose settings without touching the test set |
| **Baseline** | A simple non-learned method (average, nearest point, interpolation) the model must beat |
| **ASIO** | Low-latency Windows audio driver; the capture script prefers the UMC404HD's ASIO device |
