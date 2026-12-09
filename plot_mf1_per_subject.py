"""Per-subject MF1 for the clean ANPHY / DOD-H within- and cross-dataset evaluation.

Reads the per-subject confusion matrices written by cross_eval_test.py
(<name>_cm_persubject.npz) and produces, separately for each trained model:
  - a bar plot (one bar per test subject, sorted, mean as dashed line),
    one panel per target dataset (within + cross)
  - a box/strip plot (one box per target dataset, subjects as dots)
plus a CSV with per-subject metrics and a CSV with summary statistics.

MF1 is always averaged over all K classes: a class with no true and no
predicted epochs for a subject gets F1 = 0.

Usage:
    python plot_mf1_per_subject.py --in-dir results/clean --out-dir results/clean/mf1_per_subject

    # mixed: ANPHY clean model/data + DOD-H 5-classes model/data
    python plot_mf1_per_subject.py --in-dir results/mixed_anphyclean_dodh5 \
        --out-dir results/mixed_anphyclean_dodh5/mf1_per_subject \
        --label-anphy "ANPHY clean" --label-dodh "DOD-H 5cl" \
        --file anphy_to_anphy=results/clean/anphy_to_anphy_cm_persubject.npz \
        --file dodh_to_dodh=results/cross_eval/dodh_to_dodh_cm_persubject.npz
"""
import os
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGES = ['W', 'N1', 'N2', 'N3', 'REM']

# colour follows the TARGET dataset (same in every figure)
DS = {
    'anphy': {'label': 'ANPHY clean', 'color': '#257de0'},
    'dodh':  {'label': 'DOD-H clean', 'color': '#f47230'},
}
MODELS = ['anphy', 'dodh']
TEXT = '#1f1f1f'
TEXT2 = '#6b6b6b'
GRID = '#e6e6e6'


def per_class_f1(cm):
    """F1 per class from a KxK confusion matrix (rows = true, cols = predicted). 0 if undefined."""
    cm = np.asarray(cm, dtype=float)
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    denom = 2 * tp + fp + fn
    return np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)


def load_rows(in_dir, overrides=None):
    overrides = overrides or {}
    rows = []
    for src in MODELS:
        for tgt in MODELS:
            key = f'{src}_to_{tgt}'
            f = overrides.get(key, os.path.join(in_dir, f'{key}_cm_persubject.npz'))
            print(f'[INFO] {key}: {f}')
            d = np.load(f, allow_pickle=True)
            for subj, cm in zip(d['subjects'], d['cm_per_subject']):
                f1 = per_class_f1(cm)
                row = {
                    'trained_on': DS[src]['label'],
                    'tested_on': DS[tgt]['label'],
                    'eval': 'within' if src == tgt else 'cross',
                    'subject': str(subj),
                    'n_epochs': int(cm.sum()),
                    'acc': np.trace(cm) / cm.sum(),
                    'mf1': f1.mean(),
                }
                for k, s in enumerate(STAGES[:len(f1)]):
                    row[f'f1_{s}'] = f1[k]
                    row[f'n_{s}'] = int(cm[k].sum())
                rows.append(row)
    return pd.DataFrame(rows)


def style_axis(ax):
    for sp in ['top', 'right']:
        ax.spines[sp].set_visible(False)
    for sp in ['left', 'bottom']:
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 1)


def short_id(s):
    return s if len(s) <= 14 else s[:8]  # DOD-H UUIDs -> first 8 chars


def bar_figure(df, src, out_path):
    sub = df[df.trained_on == DS[src]['label']]
    targets = [src] + [t for t in MODELS if t != src]  # within first
    n = [len(sub[sub.tested_on == DS[t]['label']]) for t in targets]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True,
                             gridspec_kw={'width_ratios': n})
    for ax, tgt in zip(axes, targets):
        d = sub[sub.tested_on == DS[tgt]['label']].sort_values('mf1', ascending=False)
        x = np.arange(len(d))
        ax.bar(x, d.mf1, width=0.8, color=DS[tgt]['color'], edgecolor='white', linewidth=1)
        m = d.mf1.mean()
        ax.axhline(m, color=TEXT, linestyle='--', linewidth=1.2)
        ax.text(len(d) - 0.5, m + 0.015, f'mean {m:.3f} (± {d.mf1.std(ddof=1):.3f} SD)',
                ha='right', va='bottom', fontsize=8, color=TEXT)
        ax.set_xticks(x)
        ax.set_xticklabels([short_id(s) for s in d.subject], rotation=90, fontsize=7)
        kind = 'within' if tgt == src else 'cross'
        ax.set_title(f'Test: {DS[tgt]["label"]} ({kind}, n={len(d)})', fontsize=10, color=TEXT, loc='left')
        ax.set_xlim(-0.6, len(d) - 0.4)
        style_axis(ax)
    axes[0].set_ylabel('Macro F1 (5 classes)', color=TEXT)
    fig.suptitle(f'Per-subject MF1 — model trained on {DS[src]["label"]}',
                 fontsize=12, color=TEXT, x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print('[INFO] saved', out_path)


def box_figure(df, src, out_path):
    sub = df[df.trained_on == DS[src]['label']]
    targets = [src] + [t for t in MODELS if t != src]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(5, 5))
    for i, tgt in enumerate(targets):
        v = sub[sub.tested_on == DS[tgt]['label']].mf1.values
        ax.boxplot(v, positions=[i], widths=0.5, showfliers=False,
                   medianprops=dict(color=TEXT, linewidth=1.5),
                   boxprops=dict(color=TEXT2), whiskerprops=dict(color=TEXT2), capprops=dict(color=TEXT2))
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=28, color=DS[tgt]['color'],
                   edgecolor='white', linewidth=1, zorder=3)
        ax.scatter([i], [v.mean()], marker='D', s=36, color='white', edgecolor=TEXT, zorder=4)
        ax.text(i + 0.3, np.median(v), f'median {np.median(v):.3f}\nmean {v.mean():.3f}',
                fontsize=7.5, color=TEXT, va='center')
    kinds = ['within', 'cross']
    ax.set_xticks(range(len(targets)))
    ax.set_xticklabels([f'{DS[t]["label"]}\n({k}, n={len(sub[sub.tested_on == DS[t]["label"]])})'
                        for t, k in zip(targets, kinds)], fontsize=9, color=TEXT)
    ax.set_xlim(-0.6, len(targets) - 0.1)
    style_axis(ax)
    ax.set_ylabel('Macro F1 (5 classes)', color=TEXT)
    ax.set_title(f'Trained on {DS[src]["label"]}\n(dots = subjects, ◇ = mean)', fontsize=10, color=TEXT, loc='left')
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print('[INFO] saved', out_path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--in-dir', default='results/clean')
    p.add_argument('--out-dir', default='results/clean/mf1_per_subject')
    p.add_argument('--label-anphy', default=DS['anphy']['label'], help='display name for the ANPHY dataset/model')
    p.add_argument('--label-dodh', default=DS['dodh']['label'], help='display name for the DOD-H dataset/model')
    p.add_argument('--file', action='append', default=[], metavar='SRC_to_TGT=PATH',
                   help='override one input, e.g. --file dodh_to_dodh=results/cross_eval/dodh_to_dodh_cm_persubject.npz')
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    DS['anphy']['label'] = a.label_anphy
    DS['dodh']['label'] = a.label_dodh
    overrides = dict(x.split('=', 1) for x in a.file)

    df = load_rows(a.in_dir, overrides)
    df.to_csv(os.path.join(a.out_dir, 'mf1_per_subject.csv'), index=False, float_format='%.4f')

    summary = (df.groupby(['trained_on', 'tested_on', 'eval'], sort=False)
                 .agg(n_subjects=('mf1', 'size'), mf1_mean=('mf1', 'mean'), mf1_std=('mf1', 'std'),
                      mf1_median=('mf1', 'median'), mf1_min=('mf1', 'min'), mf1_max=('mf1', 'max'),
                      acc_mean=('acc', 'mean'))
                 .reset_index())
    summary.to_csv(os.path.join(a.out_dir, 'mf1_summary.csv'), index=False, float_format='%.4f')
    print(summary.to_string(index=False, float_format='%.3f'))

    for src in MODELS:
        bar_figure(df, src, os.path.join(a.out_dir, f'{src}_trained_mf1_bar.png'))
        box_figure(df, src, os.path.join(a.out_dir, f'{src}_trained_mf1_box.png'))


if __name__ == '__main__':
    main()
