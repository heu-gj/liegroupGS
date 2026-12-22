"""Visualize route provenance and historical observation coverage."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

OUT = Path(__file__).resolve().parent


def provenance_plot(rows):
    colors = {'train':'#426b8a','val':'#398171','test':'#9ca3af'}
    positions = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(11.2, 3.1), layout='constrained')
    ax.bar(positions, [int(r['frames']) for r in rows], color=[colors[r['split']] for r in rows], width=.72)
    ax.set(xticks=positions, xticklabels=[r['trajectory_id'][5:] for r in rows], yticks=[0, 5, 10, 15],
           ylim=(0, 18), xlabel='Trajectory ID', ylabel='Frames', title='Replica office_1 original capture')
    ax.legend(handles=[Patch(color=colors[k],label=name) for k,name in
                      [('train','Train (14)'),('val','Existing validation (3)'),('test','Sealed test (3, metadata only)')]],
              loc='upper center', ncol=3, frameon=False)
    ax.spines[['top','right']].set_visible(False)
    fig.savefig(OUT/'trajectory_inventory.png', dpi=175)
    plt.close(fig)


def coverage_plot(coverage):
    legacy = coverage['historical_validation']
    tracks = sorted(legacy)
    x = np.arange(len(tracks))
    fig, (a,b) = plt.subplots(1,2,figsize=(10.2, 3.7), gridspec_kw={'width_ratios':[2,1]}, layout='constrained')
    for shift, key, text, color in ((-.17,'largest_A','A largest component','#426b8a'),
                                    (.17,'prefix_A','A prefix chain','#398171')):
        bars=a.bar(x+shift,[legacy[k][key] for k in tracks],.31,label=text,color=color)
        a.bar_label(bars,padding=2,fontsize=9)
    a.axhline(14,color='#a5463b',ls='--',lw=1,label='Original 14-frame threshold')
    a.set(xticks=x,xticklabels=tracks,ylim=(0,18),ylabel='Covered frames',
          title='Historical validation graphs')
    a.legend(loc='upper left',fontsize=8,frameon=False)
    for i,k in enumerate(tracks):
        a.text(i,-.18,f"{legacy[k]['independent_B_edges']} B evaluation edges",
               ha='center',transform=a.get_xaxis_transform(),fontsize=8)
    b.axis('off')
    b.text(.5,.63,'0',fontsize=44,ha='center',transform=b.transAxes,color='#426b8a')
    b.text(.5,.40,'Independent candidates',fontsize=11,ha='center',transform=b.transAxes)
    b.text(.5,.28,'No new ORB or PnP runs',fontsize=9,ha='center',transform=b.transAxes,color='#505861')
    fig.savefig(OUT/'candidate_graph_coverage.png',dpi=175)
    plt.close(fig)


if __name__=='__main__':
    with (OUT/'trajectory_inventory.csv').open(newline='') as source:
        provenance_plot(list(csv.DictReader(source)))
    coverage_plot(json.loads((OUT/'coverage_summary.json').read_text()))
