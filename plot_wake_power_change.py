"""Wach-EEG ANPHY vs. DOD-H: relative Power innerhalb der Wachphase.

Pro Subjekt (nur Wach-Epochen, y == 0):
  PSD je Epoche (Welch, 4-s-Hann, 50 % Overlap), gemittelt über alle Wach-Epochen
  Gesamtpower = mittlere PSD in TOTAL (0.5-40 Hz)
  Kurve:     log10( PSD_W(f) / Gesamtpower_W )                 je Frequenz-Bin
  Bandwert:  log10( mittlere PSD_W im Band / Gesamtpower_W )
  -> Hardware-/Verstärkungsunterschiede fallen heraus, Schlaf spielt keine Rolle.

Statistik pro Frequenzband (Subjekt = Einheit):
  Welch-t-Test ANPHY vs. DOD-H, Bonferroni über die Anzahl Bänder.
Gruppen: Dateien mit "EPCTL" im Namen = ANPHY, alle anderen = DOD-H.

Usage: python plot_wake_power_change.py [dset/all] [--out band_out] [--alpha 0.05]
                                        [--xlim 0.5 40] [--no-smooth] [--sd]
"""
import argparse, glob, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.signal import welch
from scipy.stats import ttest_ind
from scipy.interpolate import make_interp_spline

# Frequenzabschnitte (Haberecht 2022)
BANDS = {"Delta": (1, 3), "Theta": (4, 7), "Alpha": (8, 13), "Spindeln": (12, 14), "Beta": (13, 40)}
TOTAL = (0.5, 40)                  # Bereich für die Gesamtpower (Normierung)
WAKE = 0
GROUPS = ("ANPHY", "DOD-H")
COLORS = {"ANPHY": "#0000ff", "DOD-H": "#f5a623", "diff": "black"}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "font.size": 13,
})


def group_of(path):
    return "ANPHY" if "EPCTL" in os.path.basename(path) else "DOD-H"


def subject_wake_psd(path, win_s=4):
    """Mittlere PSD über alle Wach-Epochen (None, wenn keine vorhanden)."""
    d = np.load(path, allow_pickle=False)
    x, y, fs = d["x"], d["y"], int(np.asarray(d["fs"]).item())
    if not (y == WAKE).any():
        return None, None
    f, P = welch(x[y == WAKE], fs=fs, nperseg=win_s * fs, noverlap=win_s * fs // 2,
                 window="hann", axis=1)
    return f, P.mean(0)


def band_mean(f, P, lo, hi):
    m = (f >= lo) & (f <= hi)
    return P[..., m].mean(-1)


def stars(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "n.s."


def smooth_curve(f, y, smooth=True, n=2000):
    """Nur Darstellung: kubischer Spline durch die Welch-Bins."""
    if not smooth:
        return f, y
    fs_ = np.linspace(f[0], f[-1], n)
    return fs_, make_interp_spline(f, y, k=3)(fs_)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default="dset/all")
    ap.add_argument("--out", default="band_out")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--xlim", type=float, nargs=2, default=(0.5, 40))
    ap.add_argument("--no-smooth", dest="smooth", action="store_false")
    ap.add_argument("--sd", action="store_true", help="±SD-Bänder zeigen")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    W, f = {g: [] for g in GROUPS}, None
    for path in sorted(glob.glob(os.path.join(a.folder, "*.npz"))):
        f_, w = subject_wake_psd(path)
        if w is None:
            print(f"{os.path.basename(path)}: keine Wach-Epochen, übersprungen")
            continue
        f = f_
        W[group_of(path)].append(w)
    W = {g: np.array(v) for g, v in W.items()}
    n = {g: len(W[g]) for g in GROUPS}

    # Normierung auf die eigene Wach-Gesamtpower (je Subjekt)
    total = {g: band_mean(f, W[g], *TOTAL)[:, None] for g in GROUPS}
    keep = (f >= TOTAL[0]) & (f <= TOTAL[1])
    fk = f[keep]
    curve = {g: np.log10(W[g] / total[g])[:, keep] for g in GROUPS}

    # ---------------- Statistik pro Band: ANPHY vs. DOD-H ----------------
    nb, rows = len(BANDS), []
    for b, (lo, hi) in BANDS.items():
        bv = {g: np.log10(band_mean(f, W[g], lo, hi) / total[g][:, 0]) for g in GROUPS}
        tw = ttest_ind(bv["ANPHY"], bv["DOD-H"], equal_var=False)
        row = {"band": b, "lo_hz": lo, "hi_hz": hi}
        for g in GROUPS:
            row[f"{g}_mean_log10rel"] = bv[g].mean()
            row[f"{g}_sd_log10rel"] = bv[g].std(ddof=1)
        row.update({"diff_A_minus_D": bv["ANPHY"].mean() - bv["DOD-H"].mean(),
                    "welch_t": tw.statistic, "welch_p": tw.pvalue,
                    "welch_p_bonf": min(tw.pvalue * nb, 1)})
        # Frequenz mit dem größten Gruppenunterschied im Band
        mb = (fk >= lo) & (fk <= hi)
        dcurve = curve["ANPHY"].mean(0)[mb] - curve["DOD-H"].mean(0)[mb]
        row["max_diff_hz"] = fk[mb][np.argmax(np.abs(dcurve))]
        rows.append(row)
    res = pd.DataFrame(rows)
    res["sig"] = res["welch_p_bonf"] < a.alpha
    res.to_csv(os.path.join(a.out, "wake_relpower_bands.csv"), index=False)

    # ---------------- Plot ----------------
    fig, (ax, sax) = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True,
                                  gridspec_kw=dict(height_ratios=[6, .6], hspace=0))
    edges = sorted({e for lo_hi in BANDS.values() for e in lo_hi})
    for a_ in (ax, sax):
        a_.grid(True, axis="x", linestyle="--", color="0.8", linewidth=.7)
        for e in edges:
            a_.axvline(e, color="0.45", linestyle="--", linewidth=.9, zorder=1)
        a_.set_axisbelow(True)
    ax.grid(True, axis="y", linestyle="--", color="0.8", linewidth=.7)

    for b, (lo, hi) in BANDS.items():
        if hi > a.xlim[0] and lo < a.xlim[1]:
            xc = (max(lo, a.xlim[0]) + min(hi, a.xlim[1])) / 2
            ax.text(xc, 1.01, b, transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom", fontsize=10, color="0.3")

    for g in GROUPS:
        m, s = curve[g].mean(0), curve[g].std(0, ddof=1)
        if a.sd:
            ax.fill_between(fk, m - s, m + s, color=COLORS[g], alpha=.15, linewidth=0)
        ax.plot(*smooth_curve(fk, m, a.smooth), color=COLORS[g], linewidth=2, zorder=3)

    # signifikante Bänder: Stelle des größten Unterschieds markieren (Verbindungslinie + Sterne)
    for _, r in res[res["sig"]].iterrows():
        i = np.argmin(np.abs(fk - r.max_diff_hz))
        ya, yd = curve["ANPHY"].mean(0)[i], curve["DOD-H"].mean(0)[i]
        ax.plot([fk[i], fk[i]], [ya, yd], color="black", linewidth=1.2, zorder=4)
        ax.plot([fk[i]] * 2, [ya, yd], "o", ms=5, color="black", zorder=4)
        ax.annotate(stars(r.welch_p_bonf), (fk[i], max(ya, yd)), xytext=(0, 6),
                    textcoords="offset points", ha="center", fontsize=11)

    ax.set_ylabel(r"relative Power ($\log_{10}$ PSD / Gesamtpower)")

    # Signifikanz-Streifen: ANPHY ≠ DOD-H je Band
    for _, r in res[res["sig"]].iterrows():
        sax.broken_barh([(r.lo_hz, r.hi_hz - r.lo_hz)], (.15, .7),
                        facecolor=COLORS["diff"], edgecolor="white", linewidth=1.2, zorder=3)
    sax.set_ylim(0, 1)
    sax.set_yticks([])
    sax.set_xlabel("Frequenz [Hz]")
    sax.set_xlim(*a.xlim)

    handles = [Line2D([], [], color=COLORS[g], linewidth=2) for g in GROUPS] + [Patch(color="black")]
    labels = [f"{g} (n={n[g]})" for g in GROUPS] + ["ANPHY $\\neq$ DOD-H (Band)"]
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True,
               fancybox=True, edgecolor="0.8", bbox_to_anchor=(.5, 0))
    fig.text(.5, -.02, f"Balken: Band signifikant (Welch-t auf Band-Relativpower, "
             f"Bonferroni, {nb} Baender, $\\alpha$={a.alpha}); Linie: Ort des groessten Unterschieds",
             ha="center", va="top", fontsize=9, color="0.3")
    fig.subplots_adjust(left=.12, right=.97, top=.93, bottom=.2)
    out = os.path.join(a.out, "wake_relpower.png")
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)

    pd.set_option("display.width", 200)
    print(res[["band", "ANPHY_mean_log10rel", "DOD-H_mean_log10rel", "diff_A_minus_D",
               "welch_t", "welch_p_bonf", "sig"]].round(4).to_string(index=False))
    print(f"n: {n}. Fertig: {out}, {a.out}/wake_relpower_bands.csv")


if __name__ == "__main__":
    main()