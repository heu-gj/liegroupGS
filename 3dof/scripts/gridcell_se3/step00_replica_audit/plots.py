from common import *
os.environ['MPLCONFIGDIR']=str(OUT/'plot_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    setup();d=read(DATA/'transforms.json');p=read(OUT/'pose_distribution.json');T=np.array([f['T_c2w'] for f in d['frames']]);P=T[:,:3,3];split=read(OUT/'split_proposal.json');colors=dict(train='#0072b2',val='#d55e00',test='#009e73')
    fig,ax=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
    for tr in p['trajectory_stats']:
        ids=tr['frame_ids'];xyz=P[ids];col=colors[tr['split']]
        ax[0,0].plot(xyz[:,0],xyz[:,2],'-',color=col,alpha=.65);ax[0,1].plot(xyz[:,0],xyz[:,1],'.-',color=col,alpha=.65)
    for s,c in colors.items():ax[0,0].plot([],[],color=c,label=s)
    ax[0,0].set(title='office_0: all 20 camera paths',xlabel='World X (m)',ylabel='World Z (m)',aspect='equal');ax[0,0].legend()
    ax[0,1].set(title='Vertical coverage is limited',xlabel='World X (m)',ylabel='World Y up (m)',aspect='equal')
    R=T[:,:3,:3]@np.diag([1,-1,-1]);pitch=np.rad2deg(np.arcsin(np.clip(-R[:,1,2],-1,1)));roll=np.rad2deg(np.arctan2(R[:,1,0],R[:,1,1]));yaw=np.rad2deg(np.arctan2(R[:,0,2],R[:,2,2]))
    ax[1,0].hist(roll,bins=25,alpha=.5,label='roll Z');ax[1,0].hist(pitch,bins=25,alpha=.5,label='pitch X');ax[1,0].set(title='Capture rotation: limited roll/pitch',xlabel='Degrees',ylabel='Frames');ax[1,0].legend()
    sv=np.array(p['adjacent_twist_normalized_spectrum']['singular_values']);ax[1,1].bar(np.arange(1,7),sv);ax[1,1].set(title=f'6D numerical rank, energy entropy rank {p["adjacent_twist_normalized_spectrum"]["energy_entropy_rank"]:.2f}',xlabel='Singular index',ylabel='Singular value (5 deg / 50 mm units)')
    fig.suptitle('GridCell-SE3-LiePose Step00: real data audit only, no training')
    dest=OUT/'figures';dest.mkdir(exist_ok=True)
    for suffix in ['png','pdf']:fig.savefig(dest/f'office0_coverage.{suffix}',dpi=170)
    plt.close(fig)
    ids=[0,45,75,120,180,215,240,299];fig,axs=plt.subplots(2,4,figsize=(12,5),constrained_layout=True)
    for i,a in zip(ids,axs.flat):
        a.imshow(Image.open(DATA/d['frames'][i]['rgb']));a.set_title(f'ID {i} / {d["frames"][i]["split"]}');a.axis('off')
    fig.suptitle('Actual office_0 v2 RGB files (not generated previews)')
    fig.savefig(dest/'office0_RGB_gallery.png',dpi=160);plt.close(fig)
    write('figure_manifest.json',dict(files=[str(dest/'office0_coverage.png'),str(dest/'office0_coverage.pdf'),str(dest/'office0_RGB_gallery.png')],source='actual stored poses and RGB; deterministic inspection IDs only',training=False,GPU=False))
if __name__=='__main__':main()
