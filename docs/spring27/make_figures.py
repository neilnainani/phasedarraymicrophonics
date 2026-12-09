# Regenerates the figures used in READMESpring27NewMembers.md from the real data and the trained model.
# Run from PhasedArray_Software/ after prepare_dataset and train:
#   PYTHONPATH=. .venv/Scripts/python ../docs/spring27/make_figures.py ../docs/spring27

import os, sys, numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from ai_model.config import Config
from ai_model import acoustics as ac
from ai_model.dataset import ir_features, DB_PER_LOG_POWER, mel_filterbank
from ai_model.render import load, predict_features

OUT = sys.argv[1]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
SEQ = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f59a9a", "#b52a2b"])
plt.rcParams.update({"font.size": 10, "text.color": TXT, "axes.labelcolor": TXT2, "axes.edgecolor": "#bdbdbd",
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "axes.facecolor": "white", "axes.titlesize": 11, "axes.titleweight": "bold"})
cfg = Config(); d, mc = cfg.data, cfg.model

# ---------- Figure 1: legacy delay-and-sum geometry ----------
fig, ax = plt.subplots(figsize=(7.6, 4.2))
S, SOD, SAD = 6.0, 4.2, 2.6
mics = np.array([0.0, S / 2, S])
for i, x in enumerate(mics):
    ax.plot([x, SOD], [0, SAD], color=TXT2, lw=1, ls="--", zorder=1)
    lx, ly = x + 0.3 * (SOD - x), 0.3 * SAD
    ax.text(lx + (0.12 if x > SOD else -0.12), ly, f"d{i+1}", color=TXT2, ha="left" if x > SOD else "right")
ax.scatter(mics, np.zeros(3), s=90, color=BLUE, zorder=3, edgecolor="white", linewidth=2)
for i, x in enumerate(mics):
    ax.text(x, -0.42, f"Mic {i+1}\nx = {x:g}", ha="center", va="top", color=TXT)
ax.scatter([SOD], [SAD], s=110, color=ORANGE, zorder=3, edgecolor="white", linewidth=2)
ax.text(SOD + 0.15, SAD + 0.1, "Target (speaker)", color=TXT, va="bottom")
ax.annotate("", xy=(SOD, 0), xytext=(SOD, SAD), arrowprops=dict(arrowstyle="<->", color=TXT2, lw=1))
ax.text(SOD - 0.08, SAD * 0.62, "SAD", color=TXT2, ha="right", va="center", fontsize=9)
ax.annotate("", xy=(0, -1.25), xytext=(S, -1.25), arrowprops=dict(arrowstyle="<->", color="#9c9c9c", lw=1))
ax.text(S / 2, -1.38, "TOTALSPREAD (Mic 1 to last mic, evenly spaced)", color=TXT2, ha="center", va="top", fontsize=9)
ax.annotate("", xy=(0, -1.95), xytext=(SOD, -1.95), arrowprops=dict(arrowstyle="<->", color=TXT2, lw=1))
ax.text(SOD / 2, -2.08, "SOD (along the array from Mic 1)", color=TXT2, ha="center", va="top", fontsize=9)
ax.text(S + 0.25, SAD - 0.2, "SAD = perpendicular\ndistance from the\narray line", color=TXT2, va="top", fontsize=8.5)
ax.axhline(0, color="#bdbdbd", lw=1, zorder=0)
ax.set_xlim(-0.8, S + 2.6); ax.set_ylim(-2.7, SAD + 0.8); ax.axis("off")
ax.set_title("Legacy delay-and-sum geometry (pythonfiles/distanceCalc.py)", loc="left")
fig.text(0.01, 0.01, "d_i = sqrt((SOD - x_i)^2 + SAD^2);  delay_i = round((d_max - d_i) / 343 m/s x FS) samples prepended",
         color=TXT2, fontsize=8.5)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_delay_and_sum_geometry.png"), dpi=160); plt.close(fig)

# ---------- Figure 2: recording -> IR -> training target ----------
name = "Grid_X0.9_Y0.85_Z0"; mic = 3
sr, x, _ = ac.read_wav(os.path.join(d.recordings_dir, name, "INDIV", f"Mic{mic}_{name}.wav"))
blob = torch.load(d.cache_file, weights_only=False)
P = blob["positions"]; i = int(torch.argmin(((P[:, :2] - torch.tensor([0.9, 0.85])) ** 2).sum(1)))
h = blob["irs"][i, blob["mic_ids"].index(mic)].numpy(); fs = blob["sr"]
F = (ir_features(torch.tensor(h), mc, d) * DB_PER_LOG_POWER).numpy()
fig, axs = plt.subplots(1, 3, figsize=(12, 3.5), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
t = np.arange(len(x)) / sr
axs[0].plot(t, x, color=BLUE, lw=0.6)
axs[0].set_title("1  Recording (Mic3, 5 s)", loc="left"); axs[0].set_xlabel("time (s)"); axs[0].set_ylabel("amplitude")
axs[0].text(0.02, 0.95, "sweep starts ~1 s in,\nplays 3 s", transform=axs[0].transAxes, va="top", color=TXT2, fontsize=9)
k = int(0.001 * fs); env = np.convolve(h ** 2, np.ones(k) / k, "same"); env_db = 10 * np.log10(env / env.max() + 1e-12)
tt = np.arange(len(h)) / fs * 1000
axs[1].plot(tt, env_db, color=BLUE, lw=1.2)
axs[1].set_ylim(-70, 3); axs[1].set_title("2  Impulse response (energy)", loc="left")
axs[1].set_xlabel("time after onset (ms)"); axs[1].set_ylabel("dB re. peak"); axs[1].grid(color=GRID, lw=0.6)
fb = mel_filterbank(mc, d).numpy(); freqs = np.linspace(0, mc.model_sr / 2, fb.shape[0])
centers = [freqs[np.argmax(fb[:, b])] for b in range(fb.shape[1])]
im = axs[2].imshow(F, origin="lower", aspect="auto", cmap=SEQ, extent=[0, F.shape[1] * 64, -0.5, F.shape[0] - 0.5])
yt = [0, 3, 7, 11, 15]; axs[2].set_yticks(yt); axs[2].set_yticklabels([f"{centers[b]:.0f}" for b in yt])
axs[2].set_xlabel("time frame (ms, 64 ms steps)"); axs[2].set_ylabel("band centre (Hz)")
axs[2].set_title("3  Training target: 16 bands x 6 frames", loc="left")
cb = fig.colorbar(im, ax=axs[2], fraction=0.05); cb.set_label("log band energy (dB)", color=TXT2); cb.outline.set_visible(False)
fig.suptitle(f"From one recording to one training target  ({name}, Mic3)", x=0.01, ha="left", fontweight="bold")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_recording_to_target.png"), dpi=160); plt.close(fig)

# ---------- Figure 3: measured vs predicted level over the October grid ----------
model, mc2, dc2, norm = load(cfg.train.checkpoint_file)
feats_meas = ir_features(blob["irs"], mc, d)                         # [P,M,B,T] ln power
lvl = lambda f: 10 * np.log10(np.exp(f.double().numpy()).sum(axis=(-1, -2)))   # total in-band energy, dB
meas = lvl(feats_meas).mean(1)                                      # mean over mics, [P]
ref = meas.mean(); meas -= ref
xs, ys = np.linspace(0.4, 1.9, 46), np.linspace(0.1, 1.1, 31)
pred = np.zeros((len(ys), len(xs)))
with torch.no_grad():
    for a, yv in enumerate(ys):
        for b, xv in enumerate(xs):
            pred[a, b] = lvl(predict_features(model, mc2, norm, [xv, yv, 0.0])).mean() - ref
lim = float(np.ceil(max(np.abs(meas).max(), np.abs(pred).max()) * 2) / 2)
nrm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
test = [tuple(p[:2]) for p in cfg.train.val_positions]
is_test = np.array([any(abs(px - tx) < 1e-3 and abs(py - ty) < 1e-3 for tx, ty in test) for px, py in P[:, :2].tolist()])
fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
axs[0].scatter(P[:, 0], P[:, 1], c=meas, cmap=DIV, norm=nrm, s=330, marker="s", edgecolor="white", linewidth=2)
axs[0].scatter(P[is_test, 0], P[is_test, 1], s=520, marker="s", facecolor="none", edgecolor=TXT, linewidth=1.6)
axs[0].set_title("Measured (35 grid points)", loc="left")
im = axs[1].imshow(pred, origin="lower", cmap=DIV, norm=nrm, aspect="auto",
                   extent=[xs[0] - 0.0167, xs[-1] + 0.0167, ys[0] - 0.0167, ys[-1] + 0.0167])
axs[1].scatter(P[~is_test, 0], P[~is_test, 1], s=10, color="white", edgecolor=TXT2, linewidth=0.6, label="training point")
axs[1].scatter(P[is_test, 0], P[is_test, 1], s=110, marker="s", facecolor="none", edgecolor=TXT, linewidth=1.6, label="held-out test point")
axs[1].set_title("Model prediction (continuous)", loc="left")
axs[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=9)
for a in axs:
    a.set_xlabel("X (m)"); a.set_xlim(0.25, 2.05); a.set_ylim(-0.05, 1.25); a.set_aspect("equal")
axs[0].set_ylabel("Y (m)")
cb = fig.colorbar(im, ax=axs, fraction=0.03, pad=0.02); cb.set_label("in-band level vs session mean (dB)", color=TXT2); cb.outline.set_visible(False)
fig.suptitle("October 2026 grid: total in-band level, averaged over Mic2-4", x=0.01, ha="left", fontweight="bold")
fig.savefig(os.path.join(OUT, "fig_oct_grid_measured_vs_predicted.png"), dpi=160, bbox_inches="tight"); plt.close(fig)
print("level range measured", meas.min().round(2), meas.max().round(2), " predicted", pred.min().round(2), pred.max().round(2))
