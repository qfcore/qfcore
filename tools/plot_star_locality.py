"""Plot paired logical budgets, separately from measured native bytes.

python tools/plot_star_locality.py star_locality.json plots/11_star_locality.pdf
The four curves in each panel are medians over seeds; shading is the observed
seed range, not a confidence interval. The ideal shared layout is a budget,
not a library implementation. Requires matplotlib and numpy.
"""
from __future__ import annotations
import collections
import json
import sys
import numpy as np


def main(src, dst):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with open(src) as stream:
        rows = json.load(stream)
    groups = collections.defaultdict(list)
    for row in rows:
        groups[(row['family'], row['param'])].append(row)
    plt.rcParams.update({'font.size': 9, 'font.family': 'serif',
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), sharey=True)
    definitions = [('full', 'Full QF', '#c8641e', '-'),
                   ('local_retained', 'Local: retained source', '#87529b', '-'),
                   ('local_compact', 'Local: source-free hybrid', '#3a7d44', '-'),
                   ('local_ideal', 'Ideal shared budget', '#2f5fa8', '--')]
    for ax, family, title in zip(axes, ('ball', 'random'), ('A geometric ball', 'Scattered vertices')):
        values = sorted((param, group) for (fam, param), group in groups.items() if fam == family)
        x = [np.median([r['alpha'] for r in g]) for _, g in values]
        for key, label, color, line in definitions:
            if not all(key in r for _, g in values for r in g):
                raise ValueError(f'Missing {key}; regenerate the logical-budget data')
            y = [[r[key] / r['cone'] for r in g] for _, g in values]
            ax.plot(x, [np.median(v) for v in y], label=label, color=color, ls=line,
                    marker='o', mfc='white', ms=4, lw=1.6)
            ax.fill_between(x, [min(v) for v in y], [max(v) for v in y], color=color, alpha=.09, linewidth=0)
        ax.axhline(1, color='.45', lw=.8, ls=':')
        ax.set_title(title, loc='left', fontsize=11)
        ax.set_xlabel(r'Collapsed simplex fraction $\alpha=|A|/|K|$')
        ax.set_ylim(0, 3.7)
        ax.grid(axis='y', color='.9', lw=.6)
    axes[0].set_ylabel('Logical storage units / cone budget')
    axes[0].text(.96, .285, 'cone budget = 1', ha='right', transform=axes[0].transAxes, fontsize=8, color='.4')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, .14, 1, 1))
    fig.savefig(dst, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'star_locality.pdf')
