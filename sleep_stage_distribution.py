"""
Sleep-stage distribution analysis for the ANPHY and DOD-H datasets.

For every recording (npz file with label array `y`, 0=W, 1=N1, 2=N2, 3=N3, 4=REM)
the epochs are counted per category, where Wake is split into:

  * Wake (pre-sleep)      : wake epochs before the first non-wake epoch
  * Wake (intermittent)   : wake epochs between the first and the last sleep epoch
  * Wake (post-sleep)     : wake epochs after the last non-wake epoch

Outputs (default: results/sleep_stage_distribution/):
  * per_recording.csv     : absolute (epochs, minutes) and relative (%) per subject,
                            both datasets (one recording = one subject)
  * per_subject_<DSET>.csv: the same, one file per dataset
  * per_subject_long.csv  : tidy format, one row per subject x category
  * dataset_summary.csv   : pooled absolute / relative frequencies per dataset plus
                            mean +- SD of the per-recording percentages
  * *.png                 : visualizations

Usage:
    python sleep_stage_distribution.py
    python sleep_stage_distribution.py --datasets ANPHY DOD-H --out results/my_dir
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LABEL_W, LABEL_N1, LABEL_N2, LABEL_N3, LABEL_R = 0, 1, 2, 3, 4

CATEGORIES = [
    "Wake (pre-sleep)",
    "Wake (intermittent)",
    "Wake (post-sleep)",
    "N1",
    "N2",
    "N3",
    "REM",
]
WAKE_CATS = CATEGORIES[:3]

# Validated categorical palette (fixed order, one hue per category)
COLORS = dict(zip(CATEGORIES, [
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6",
]))
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#0b0b0b", "#52514e", "#e4e3df"


# --------------------------------------------------------------------------- #
# Core computation
# --------------------------------------------------------------------------- #
def categorize_recording(y):
    """Return a dict {category: n_epochs} for one hypnogram."""
    y = np.asarray(y).astype(int)
    counts = dict.fromkeys(CATEGORIES, 0)

    sleep_idx = np.flatnonzero(y != LABEL_W)
    if sleep_idx.size == 0:  # no sleep at all -> everything counts as pre-sleep wake
        counts["Wake (pre-sleep)"] = int(y.size)
        return counts

    first, last = sleep_idx[0], sleep_idx[-1]
    counts["Wake (pre-sleep)"] = int(np.sum(y[:first] == LABEL_W))
    counts["Wake (intermittent)"] = int(np.sum(y[first:last + 1] == LABEL_W))
    counts["Wake (post-sleep)"] = int(np.sum(y[last + 1:] == LABEL_W))
    counts["N1"] = int(np.sum(y == LABEL_N1))
    counts["N2"] = int(np.sum(y == LABEL_N2))
    counts["N3"] = int(np.sum(y == LABEL_N3))
    counts["REM"] = int(np.sum(y == LABEL_R))

    unknown = y.size - sum(counts.values())
    if unknown:
        print(f"  [warn] {unknown} epochs with unknown labels ignored")
    return counts


def analyze_dataset(dset_root, name):
    files = sorted(glob.glob(os.path.join(dset_root, name, "npz", "**", "*.npz"),
                             recursive=True))
    if not files:
        raise FileNotFoundError(f"No npz files found for {name} in {dset_root}")

    rows = []
    for f in files:
        npz = np.load(f, allow_pickle=True)
        y = npz["y"]
        epoch_sec = int(npz["epoch_duration"]) if "epoch_duration" in npz.files else 30
        counts = categorize_recording(y)
        total = sum(counts.values())

        # one recording per subject in ANPHY and DOD-H -> file name = subject ID
        row = {"dataset": name,
               "subject": os.path.splitext(os.path.basename(f))[0],
               "channel": os.path.basename(os.path.dirname(f)),
               "n_epochs": total,
               "epoch_sec": epoch_sec}
        for c in CATEGORIES:
            row[f"{c} [epochs]"] = counts[c]
        for c in CATEGORIES:
            row[f"{c} [min]"] = counts[c] * epoch_sec / 60
        for c in CATEGORIES:
            row[f"{c} [%]"] = 100 * counts[c] / total if total else np.nan

        # A few derived sleep metrics (useful context)
        wake_total = sum(counts[c] for c in WAKE_CATS)
        sleep = total - wake_total
        spt = sleep + counts["Wake (intermittent)"]  # sleep period time
        row["Wake total [%]"] = 100 * wake_total / total
        row["TRT [min]"] = total * epoch_sec / 60
        row["TST [min]"] = sleep * epoch_sec / 60
        row["SPT [min]"] = spt * epoch_sec / 60
        row["Sleep efficiency (TST/TRT) [%]"] = 100 * sleep / total
        row["WASO [min]"] = counts["Wake (intermittent)"] * epoch_sec / 60
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(per_rec):
    out = []
    for name, df in per_rec.groupby("dataset", sort=False):
        n_total = df["n_epochs"].sum()
        wake_total = df[[f"{c} [epochs]" for c in WAKE_CATS]].to_numpy().sum()
        for c in CATEGORIES + ["Wake total"]:
            if c == "Wake total":
                n = wake_total
                pct = df["Wake total [%]"]
                minutes = sum(df[f"{w} [min]"] for w in WAKE_CATS)
            else:
                n = df[f"{c} [epochs]"].sum()
                pct = df[f"{c} [%]"]
                minutes = df[f"{c} [min]"]
            out.append({
                "dataset": name,
                "category": c,
                "n_recordings": len(df),
                "abs_epochs": int(n),
                "abs_hours": n * df["epoch_sec"].iloc[0] / 3600,
                "rel_pooled_%": 100 * n / n_total,
                "rel_of_wake_%": (100 * n / wake_total) if c in WAKE_CATS + ["Wake total"]
                                 and wake_total else np.nan,
                "per_rec_mean_%": pct.mean(),
                "per_rec_sd_%": pct.std(ddof=1),
                "per_rec_mean_min": minutes.mean(),
                "per_rec_sd_min": minutes.std(ddof=1),
                "per_rec_median_min": minutes.median(),
            })
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.yaxis.label.set_color(TEXT_SECONDARY)
    ax.xaxis.label.set_color(TEXT_SECONDARY)
    ax.title.set_color(TEXT_PRIMARY)


def _legend(fig, **kw):
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[c]) for c in CATEGORIES]
    fig.legend(handles, CATEGORIES, frameon=False, ncol=len(CATEGORIES),
               fontsize=9, labelcolor=TEXT_SECONDARY, **kw)


def plot_pooled_stacked(summary, path):
    """One horizontal 100%-stacked bar per dataset (pooled epochs)."""
    names = list(dict.fromkeys(summary["dataset"]))
    fig, ax = plt.subplots(figsize=(10, 1.2 + 0.8 * len(names)))
    for i, name in enumerate(names):
        s = summary[summary["dataset"] == name].set_index("category")
        left = 0
        for c in CATEGORIES:
            w = s.loc[c, "rel_pooled_%"]
            ax.barh(i, w, left=left, color=COLORS[c], height=0.6,
                    edgecolor="white", linewidth=1.5)
            if w >= 4:
                ax.text(left + w / 2, i, f"{w:.1f}%", ha="center", va="center",
                        fontsize=8, color="white", fontweight="bold")
            left += w
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of all epochs (%)")
    ax.set_title("Sleep-stage distribution per dataset (pooled over recordings)",
                 loc="left", fontsize=11)
    _style(ax)
    _legend(fig, loc="lower center", bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_grouped_bars(summary, path):
    """Mean +- SD of per-recording percentages and minutes, datasets side by side."""
    names = list(dict.fromkeys(summary["dataset"]))
    hatches = ["", "//", "xx", ".."]
    x = np.arange(len(CATEGORIES))
    width = 0.8 / len(names)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for ax, (col, sd, ylab) in zip(axes, [
        ("per_rec_mean_%", "per_rec_sd_%", "Per-recording share (%)  mean ± SD"),
        ("per_rec_mean_min", "per_rec_sd_min", "Per-recording duration (min)  mean ± SD"),
    ]):
        for j, name in enumerate(names):
            s = summary[summary["dataset"] == name].set_index("category").loc[CATEGORIES]
            ax.bar(x + (j - (len(names) - 1) / 2) * width, s[col], width * 0.92,
                   yerr=s[sd], capsize=2, color=[COLORS[c] for c in CATEGORIES],
                   hatch=hatches[j % len(hatches)], edgecolor="white",
                   error_kw=dict(ecolor=TEXT_SECONDARY, lw=1), label=name)
        ax.set_xticks(x, CATEGORIES, rotation=25, ha="right")
        ax.set_ylabel(ylab)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        _style(ax)
    # dataset legend (hatch encodes dataset)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor="#b0afa9", edgecolor="white",
                             hatch=hatches[j % len(hatches)]) for j in range(len(names))]
    axes[0].legend(handles, names, frameon=False, fontsize=9, labelcolor=TEXT_SECONDARY)
    fig.suptitle("Sleep-stage frequencies per dataset", x=0.01, ha="left",
                 fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_per_recording(per_rec, path, unit="%"):
    """Stacked bar per recording, one panel per dataset."""
    names = list(dict.fromkeys(per_rec["dataset"]))
    fig, axes = plt.subplots(len(names), 1, figsize=(14, 3.6 * len(names)), squeeze=False)
    for ax, name in zip(axes[:, 0], names):
        df = per_rec[per_rec["dataset"] == name].reset_index(drop=True)
        bottom = np.zeros(len(df))
        for c in CATEGORIES:
            v = df[f"{c} [{unit}]"].to_numpy()
            ax.bar(np.arange(len(df)), v, bottom=bottom, color=COLORS[c], width=0.8,
                   edgecolor="white", linewidth=0.8)
            bottom += v
        labels = [r[:8] for r in df["subject"]]
        ax.set_xticks(np.arange(len(df)), labels, rotation=90, fontsize=7)
        ax.set_ylabel("Share (%)" if unit == "%" else "Duration (min)")
        ax.set_title(f"{name}  (n = {len(df)} recordings)", loc="left", fontsize=11)
        if unit == "%":
            ax.set_ylim(0, 100)
        _style(ax)
    _legend(fig, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_wake_breakdown(per_rec, path):
    """Box/strip plot of the three wake sub-types (minutes) per dataset."""
    names = list(dict.fromkeys(per_rec["dataset"]))
    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4.2),
                             sharey=True, squeeze=False)
    rng = np.random.default_rng(0)
    for ax, name in zip(axes[0], names):
        df = per_rec[per_rec["dataset"] == name]
        data = [df[f"{c} [min]"].to_numpy() for c in WAKE_CATS]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
                        medianprops=dict(color=TEXT_PRIMARY))
        for patch, c in zip(bp["boxes"], WAKE_CATS):
            patch.set_facecolor(COLORS[c])
            patch.set_alpha(0.35)
            patch.set_edgecolor(COLORS[c])
        for i, (d, c) in enumerate(zip(data, WAKE_CATS), start=1):
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(d)), d, s=16, color=COLORS[c],
                       edgecolor="white", linewidth=0.6, zorder=3)
        ax.set_xticks([1, 2, 3], [c.replace("Wake ", "") for c in WAKE_CATS])
        ax.set_title(name, loc="left", fontsize=11)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        _style(ax)
    axes[0, 0].set_ylabel("Wake per recording (min)")
    fig.suptitle("Wake sub-types per recording", x=0.01, ha="left",
                 fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
def per_subject_tables(per_rec):
    """Long (tidy) table: one row per subject x category."""
    rows = []
    for _, r in per_rec.iterrows():
        wake_total = sum(r[f"{w} [epochs]"] for w in WAKE_CATS)
        for c in CATEGORIES + ["Wake total"]:
            if c == "Wake total":
                n, pct = wake_total, r["Wake total [%]"]
                minutes = sum(r[f"{w} [min]"] for w in WAKE_CATS)
            else:
                n, pct, minutes = r[f"{c} [epochs]"], r[f"{c} [%]"], r[f"{c} [min]"]
            rows.append({
                "dataset": r["dataset"], "subject": r["subject"], "category": c,
                "abs_epochs": int(n), "abs_min": minutes, "rel_%": pct,
                "rel_of_wake_%": (100 * n / wake_total) if c in WAKE_CATS + ["Wake total"]
                                 and wake_total else np.nan,
            })
    return pd.DataFrame(rows)


def print_subject_report(per_rec):
    cats = CATEGORIES + ["Wake total"]
    short = {"Wake (pre-sleep)": "W-pre", "Wake (intermittent)": "W-int",
             "Wake (post-sleep)": "W-post", "Wake total": "W-total"}
    for name, df in per_rec.groupby("dataset", sort=False):
        df = df.set_index("subject")
        for unit, fmt in (("min", "{:.1f}"), ("%", "{:.1f}")):
            cols = [f"{c} [{unit}]" for c in cats if f"{c} [{unit}]" in df.columns]
            t = df[cols].copy()
            if unit == "min":
                t["Wake total [min]"] = sum(df[f"{w} [min]"] for w in WAKE_CATS)
            t.columns = [short.get(c.rsplit(" [", 1)[0], c.rsplit(" [", 1)[0]) for c in t.columns]
            if unit == "min":
                t["TRT"] = df["TRT [min]"]
            print(f"\n--- {name}: per subject [{'minutes' if unit == 'min' else '% of recording'}] ---")
            print(t.to_string(float_format=lambda v: fmt.format(v)))


def print_report(summary, per_rec):
    pd.set_option("display.width", 160)
    for name, s in summary.groupby("dataset", sort=False):
        df = per_rec[per_rec["dataset"] == name]
        print("\n" + "=" * 92)
        print(f"{name}: {len(df)} recordings, {df['n_epochs'].sum()} epochs "
              f"({df['TRT [min]'].sum() / 60:.1f} h)")
        print("=" * 92)
        t = s.set_index("category")[["abs_epochs", "abs_hours", "rel_pooled_%",
                                     "rel_of_wake_%", "per_rec_mean_%", "per_rec_sd_%",
                                     "per_rec_mean_min", "per_rec_sd_min"]]
        print(t.round(2).to_string())
        print(f"  mean TST {df['TST [min]'].mean():.1f} min | mean WASO "
              f"{df['WASO [min]'].mean():.1f} min | mean sleep efficiency "
              f"{df['Sleep efficiency (TST/TRT) [%]'].mean():.1f} %")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dset-root", default=os.path.join(here, "dset"))
    p.add_argument("--datasets", nargs="+", default=["ANPHY", "DOD-H"])
    p.add_argument("--out", default=os.path.join(here, "results", "sleep_stage_distribution"))
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    per_rec = pd.concat([analyze_dataset(args.dset_root, d) for d in args.datasets],
                        ignore_index=True)
    summary = summarize(per_rec)

    per_rec.to_csv(os.path.join(args.out, "per_recording.csv"), index=False)
    summary.to_csv(os.path.join(args.out, "dataset_summary.csv"), index=False)
    long = per_subject_tables(per_rec)
    long.to_csv(os.path.join(args.out, "per_subject_long.csv"), index=False)
    for name, df in per_rec.groupby("dataset", sort=False):
        df.to_csv(os.path.join(args.out, f"per_subject_{name}.csv"), index=False)

    print_subject_report(per_rec)
    print_report(summary, per_rec)

    if not args.no_plots:
        plot_pooled_stacked(summary, os.path.join(args.out, "pooled_distribution.png"))
        plot_grouped_bars(summary, os.path.join(args.out, "dataset_comparison.png"))
        plot_per_recording(per_rec, os.path.join(args.out, "per_recording_percent.png"), "%")
        plot_per_recording(per_rec, os.path.join(args.out, "per_recording_minutes.png"), "min")
        plot_wake_breakdown(per_rec, os.path.join(args.out, "wake_subtypes.png"))
    print(f"\nResults written to {args.out}")


if __name__ == "__main__":
    main()
