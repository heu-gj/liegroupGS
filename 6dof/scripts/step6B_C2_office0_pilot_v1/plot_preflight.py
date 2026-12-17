"""Plot office_0 input coverage and the available historical C1 metrics."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / '6dof/outputs/MS_SE3_DeepLie' / HERE.name
FIGURES = OUT / 'figures'


def load(name):
    return json.loads((OUT / name).read_text())


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=160)
    plt.close(fig)


def main():
    FIGURES.mkdir(exist_ok=True)
    result = load('support_rate_reproduction.json')
    cohorts = [result['historical_train_obs'],result['historical_val_obs']]
    fig, ax = plt.subplots(figsize=(8,4.5),layout='constrained')
    x = np.arange(len(cohorts))
    for i,(key,label) in enumerate((
        ('c1_original_rate','Original reference'),
        ('augmented_frozen_radius_rate','Augmented, frozen radius'),
        ('augmented_recalibrated_rate','Augmented, recalibrated radius'))):
        values = [100*r[key] for r in cohorts]
        bars = ax.bar(x + .23*(i-1),values,.22,label=label)
        ax.bar_label(bars,fmt='%.2f%%',fontsize=8,padding=2)
    ax.axhline(90,color='#7c4141',ls='--',label='Historical 90% threshold')
    ax.set(xticks=x,xticklabels=['Training','Validation'],ylim=(0,112),
           ylabel='Supported endpoint instances (%)',
           title='office_0 observed target support — geometry reference only')
    ax.legend(loc='lower right',fontsize=8)
    save(fig,'support_rate.png')

    with (OUT/'c1_vs_c2_equivariance.csv').open(newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['scenario']=='historical_reference_only']
    fig, axes = plt.subplots(1,3,figsize=(11,3.5),sharey=True,layout='constrained')
    for ax,tid in zip(axes,sorted({r['trajectory'] for r in rows})):
        for seed in sorted({r['c1_seed'] for r in rows}):
            seq = sorted((int(r['k']),float(r['c1_normalized_rmse'])) for r in rows
                         if r['c1_seed']==seed and r['trajectory']==tid)
            ax.plot(*zip(*seq),marker='.',label=f'C1 {seed}')
        ax.set(title=tid,xlabel='Horizon k',xticks=[1,3,5,8,10])
    axes[0].set_ylabel('Normalized orbit RMSE')
    axes[-1].legend(fontsize=8)
    fig.suptitle('Historical C1 validation trajectories')
    save(fig,'historical_c1_equivariance.png')

    jac = load('jacobian_audit.json')['historical_office0_c1_validation']
    fig, ax = plt.subplots(figsize=(7,4),layout='constrained')
    for seed, audit in jac.items():
        quantiles = np.quantile([r['singular_values'] for r in audit['rows']],[.05,.5,.95],axis=0)
        line, = ax.plot(range(1,7),quantiles[1],marker='.',label=f'C1 {seed}')
        ax.fill_between(range(1,7),quantiles[0],quantiles[2],color=line.get_color(),alpha=.13)
    ax.set(xlabel='Singular value index',ylabel='Jacobian singular value',
           title='Historical C1 validation Jacobian, median and 5–95% range')
    ax.set_yscale('log')
    ax.legend(fontsize=8)
    save(fig,'historical_c1_jacobian.png')

    infos = load('checkpoint_manifest.json')['historical_office0_step6a_seeds']
    fig, ax = plt.subplots(figsize=(7,4),layout='constrained')
    for seed, asset in infos.items():
        with (ROOT/asset['training_log']).open() as f:
            train = np.array([json.loads(line)['loss'] for line in f])
        ax.plot(np.arange(1,51)*100,train.reshape(-1,100).mean(axis=1),label=f'C1 {seed}')
    ax.set(xlabel='Optimizer updates',ylabel='Mean training loss per 100 steps',
           title='Historical C1 training curves')
    ax.legend(fontsize=8)
    save(fig,'historical_c1_training_loss.png')


if __name__ == '__main__':
    main()
