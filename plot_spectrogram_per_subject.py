"""Ganznacht-Spektrogramm (STFT, scipy) pro Subjekt, z-normiert, Farbskala -5..5.

Für jede .npz (x[n_epochs, n_samples], y, fs) werden die 30-s-Epochen zu einem
durchgehenden Signal verkettet, mit scipy.signal.stft transformiert und die
log-Leistung pro Frequenz über die Nacht z-standardisiert (z = (P - Mittel) / SD).
Darunter: Hypnogramm aus y.

Usage: python plot_spectrogram_per_subject.py [dset/all] [--out DIR] [--win 4]
       [--fmax 45] [--clim 5]
"""
import argparse, glob, os, re
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import stft

STAGES = {0: "W", 1: "N1", 2: "N2", 3: "N3", 4: "REM"}
HYPNO_ORDER = {0: 4, 4: 3, 1: 2, 2: 1, 3: 0}     # W oben, N3 unten


def subject_name(path):
    name = re.sub(r"^[0-9a-f]{8}-\d+_", "", os.path.basename(path))[:-4]
    return re.sub(r"( - fixed)? copy$", "", name)


def zscored_spectrogram(signal, fs, win_s, fmax):
    nper = int(win_s * fs)
    f, t, Z = stft(signal, fs=fs, window="hann", nperseg=nper, noverlap=nper // 2,
                   boundary=None, padded=False)
    keep = (f > 0) & (f <= fmax)
    logp = 10 * np.log10(np.abs(Z[keep]) ** 2 + 1e-20)        # dB
    z = (logp - logp.mean(1, keepdims=True)) / logp.std(1, keepdims=True)
    return f[keep], t, z


def plot_subject(path, out_dir, win_s, fmax, clim):
    d = np.load(path, allow_pickle=False)
    x, y, fs = d["x"], d["y"], float(np.asarray(d["fs"]).item())
    epoch_s = x.shape[1] / fs
    f, t, z = zscored_spectrogram(x.reshape(-1), fs, win_s, fmax)
    name = subject_name(path)

    fig, (ax, hax) = plt.subplots(2, 1, figsize=(14, 6), sharex=True,
                                  gridspec_kw=dict(height_ratios=[4, 1]))
    th = t / 3600
    im = ax.pcolormesh(th, f, z, cmap="RdBu_r", vmin=-clim, vmax=clim,
                       shading="nearest", rasterized=True)
    ax.set_ylabel("Frequenz (Hz)")
    ax.set_title(f"{name}: STFT-Spektrogramm ({win_s:g}-s-Hann-Fenster, 50 % Overlap), "
                 f"z-normiert pro Frequenz")
    cb = fig.colorbar(im, ax=[ax, hax], pad=0.01, fraction=0.03)
    cb.set_label("z-Score log-Leistung")

    # Hypnogramm (Labels außerhalb STAGES, z. B. 6, als Lücke)
    te = np.arange(len(y) + 1) * epoch_s / 3600
    level = np.array([HYPNO_ORDER.get(int(s), np.nan) for s in y], dtype=float)
    hax.stairs(level, te, baseline=None, color="black", linewidth=0.8)
    hax.set_yticks([HYPNO_ORDER[k] for k in STAGES])
    hax.set_yticklabels(list(STAGES.values()), fontsize=8)
    hax.set_ylim(-0.5, 4.5)
    hax.set_xlabel("Zeit (h)")
    hax.set_xlim(0, te[-1])
    for a in (ax, hax):
        a.spines[["top", "right"]].set_visible(False)

    out = os.path.join(out_dir, f"{name}_spectrogram.png")
    plt.savefig(out, dpi=150)
    plt.close(fig)
    return name, len(y), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default="dset/all")
    ap.add_argument("--out", default="band_out/spectrogram_per_subject")
    ap.add_argument("--win", type=float, default=4.0, help="STFT-Fensterlänge in s")
    ap.add_argument("--fmax", type=float, default=45.0, help="obere Frequenz in Hz")
    ap.add_argument("--clim", type=float, default=5.0, help="Farbskala -clim..clim")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for path in sorted(glob.glob(os.path.join(a.folder, "*.npz"))):
        try:
            name, n, out = plot_subject(path, a.out, a.win, a.fmax, a.clim)
            print(f"{name}: {n} Epochen -> {out}")
        except Exception as e:
            print(f"{subject_name(path)}: FEHLER ({e})")


if __name__ == "__main__":
    main()
