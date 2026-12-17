"""Plot the two preflight gates from the saved screening and support tables."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / 'outputs/MS_SE3_DeepLie' / HERE.name


def records(name):
    with (OUT / name).open(newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    rows = records('candidate_trajectory_screening.csv')
    support = [r for r in records('c1_c2_support_comparison.csv') if
               (r['seed'], r['split'], r['trajectory'], r['endpoint']) ==
               ('101', 'train', 'pooled', 'observed_target')]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.8, 4.2), layout='constrained')
    a.bar([r['trajectory'] for r in rows], [int(r['a_largest_component']) for r in rows],
          width=.52, color='#486581')
    a.axhline(14, ls='--', color='#8b4343', label='Original 14-frame gate')
    a.set(ylim=(0, 16), ylabel='Frames in largest A component', title='Both routes already in validation')
    a.legend(loc='lower center', fontsize=8)
    keys = ('c1_rate', 'augmented_reference_rate_fixed_radius', 'augmented_reference_rate_recalibrated_radius')
    x = np.arange(len(support))
    for i, (key, title, color) in enumerate(zip(keys,
        ('C1 reference', 'Augmented, original radius', 'Augmented, recalibrated'),
        ('#486581', '#438577', '#c88448'))):
        v = [100*float(r[key]) for r in support]
        bars = b.bar(x + (i-1)*.23, v, .22, label=title, color=color)
        b.bar_label(bars, fmt='%.1f', fontsize=8, padding=2)
    b.axhline(90, ls='--', color='#8b4343')
    b.set(xticks=x, xticklabels=[r['scene'] for r in support], ylim=(0, 110),
          ylabel='Supported observed targets (%)', title='Train endpoints, reference-only diagnostic')
    b.legend(loc='lower center', fontsize=8)
    (OUT/'figures').mkdir(exist_ok=True)
    fig.savefig(OUT/'figures/remediation_gates.png', dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    main()
