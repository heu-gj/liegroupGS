from common import *
os.environ['MPLCONFIGDIR']=str(OUT/'plot_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def main():
    g=read(OUT/'jacobian_complementarity_audit.json');records=g['per_probe'];names=['baseline','A','B','C','D'];colors=['#444444','#0072b2','#d55e00','#009e73','#cc79a7']
    fig,ax=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for n,c in zip(names,colors):
        r=next(r for r in records if r['candidate']==n and r['probe_id']=='edge_identity')
        ax[0,0].plot(range(1,7),r['right_local']['singular_values'],'o-',label=n,color=c)
    ax[0,0].set(title='Six singular values at identity (common physical units)',xlabel='Singular index',ylabel='Singular value');ax[0,0].set_yscale('log');ax[0,0].legend()
    er=[[r['right_local']['squared_singular_entropy_rank'] for r in records if r['candidate']==n] for n in names]
    ax[0,1].boxplot(er,labels=names,showfliers=True);ax[0,1].set(title='Jacobian energy entropy rank: 473 fixed probes',ylabel='exp(H(s^2 / sum(s^2)))',ylim=(0,6.3))
    for n,c in [('A',colors[1]),('C',colors[3])]:
        for offset,pair in enumerate([(0,1),(0,2),(1,2)]):
            r=next(r for r in g['branch_pairs'] if r['candidate']==n and (r['branch_a'],r['branch_b'])==pair)
            xx=np.arange(len(r['principal_angles_deg']))+.1*offset
            ax[1,0].plot(xx,r['principal_angles_deg'],'o-',color=c,alpha=.5+.2*offset,label=f'{n} pair {pair}')
    ax[1,0].set(title='Input row-space principal angles, identity',xlabel='Principal angle index',ylabel='Degrees');ax[1,0].legend(fontsize=8)
    cond=[[r['right_local']['condition_full_input'] for r in records if r['candidate']==n] for n in names]
    ax[1,1].boxplot(cond,labels=names,showfliers=True);ax[1,1].set_yscale('log');ax[1,1].set(title='Right body Jacobian condition numbers',ylabel='sigma_max / sigma_min')
    fig.suptitle('Step 1D.0: analytic geometry, no training\nFull input row space is R6; entropy and group law are separate checks',fontsize=13)
    dest=OUT/'figures';dest.mkdir(exist_ok=True)
    for suffix in ['png','pdf']:fig.savefig(dest/f'geometry_audit.{suffix}',dpi=180)
    plt.close(fig)
    write('figure_manifest.json',dict(files=[str(dest/f'geometry_audit.{s}') for s in ['png','pdf']],source='saved per-probe Jacobian singular values and principal angles',no_model_or_data_updates=True))
if __name__=='__main__':setup();main()
