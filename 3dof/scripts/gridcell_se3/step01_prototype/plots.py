"""Export static mathematical diagnostic figures from frozen evidence."""
from common import *
os.environ['MPLCONFIGDIR']=str(OUT/'plot_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    cfg,grid=load_frozen();jac=read(OUT/'jacobian_audit.json');rank=read(OUT/'effective_rank.json');eq=read(OUT/'se3_equivariance_audit.json');arr=np.load(OUT/'spatial_probe_arrays.npz');out=OUT/'figures';out.mkdir(exist_ok=True);files=[];colors={'S':'#2878b5','M':'#ef8a28','L':'#269f76','S+M+L':'#7e57a5'}
    def save(fig,name):
        for ext in ('png','pdf'):
            p=out/(name+'.'+ext);fig.savefig(p,dpi=180,bbox_inches='tight');files.append(str(p))
        plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(17,9),constrained_layout=True);fig.suptitle('GridCell-SE3-LiePose Step01: CPU mathematical prototype (no training)')
    ax=axes[0,0]
    for i,s in enumerate(grid.scales):
        vals=sorted({u['wavelength_m'] for u in cfg['units'] if u['scale']==s});ax.bar([i-.14,i+.14],vals,width=.24,color=colors[s]);ax.text(i,max(vals)+.15,f'{vals[0]:.3f}, {vals[1]:.3f} m',ha='center',fontsize=9)
    ax.set(xticks=range(3),xticklabels=grid.scales,ylabel='Physical wavelength (m)',title='TRAIN-only fixed wavelengths')
    ax=axes[0,1]
    for s in colors:ax.plot(arr['radii_m'],arr['response_'+s].mean(1),label=s,color=colors[s])
    ax.set(xlabel='Displacement norm (m)',ylabel='Feature RMS difference',title='Distinct finite-distance responses');ax.legend()
    ax=axes[0,2];G=np.array(jac['metric_at_representative']);im=ax.imshow(G,cmap='viridis');ax.set(xticks=range(6),xticklabels=['wx','wy','wz','vx','vy','vz'],yticks=range(6),yticklabels=['wx','wy','wz','vx','vy','vz'],title='Constant raw pullback metric J.T J');fig.colorbar(im,ax=ax,shrink=.75)
    ax=axes[1,0];raw=rank['Jacobian_representative']['joint_raw']['singular_values'];scaled=rank['Jacobian_representative']['joint_reference_scaled']['singular_values'];ax.plot(range(1,7),raw,'o-',label='raw: rad and m');ax.plot(range(1,7),scaled,'s-',label='5deg / 50mm-scaled');ax.set(yscale='log',xlabel='Singular value index',ylabel='Singular value',title='Full 6DoF local sensitivity');ax.legend()
    ax=axes[1,1];lp=rank['latent_covariance'];width=.25
    for i,b in enumerate(['position','rotation','joint']):ax.bar(np.arange(2)+(i-1)*width,[lp[g][b]['energy_entropy_effective_rank'] for g in ['train','val']],width=width,label=b)
    ax.set(xticks=range(2),xticklabels=['TRAIN','validation'],ylabel='Covariance energy entropy rank',title='Sample covariance is not Jacobian rank');ax.legend()
    ax=axes[1,2];cases=eq['cases'];ax.bar(['Translation','General rotation','General SE(3)'],[max(r['numerical_closure_RMS'],1e-16) for r in cases],color=['#269f76','#c65353','#c65353']);ax.set(yscale='log',ylabel='Independent synthetic probe RMS',title='Linear feature-span closure');ax.tick_params(axis='x',labelrotation=15)
    save(fig,'prototype_overview')
    eps=torch.linspace(-.001,.001,1001);axis=torch.tensor([1.,2.,-3.]);axis/=axis.norm();R=so3_exp((math.pi+eps[:,None])*axis);z=rotation_encoding(R);logs=so3_log(R);fig,axes=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    for i in range(9):axes[0].plot(eps.numpy(),z[:,i].numpy(),lw=1)
    axes[0].set(xlabel='Angle - pi (rad)',ylabel='Matrix feature value',title='Encoding stays continuous across pi')
    axes[1].plot(eps.numpy(),(logs@axis).numpy());axes[1].set(xlabel='Angle - pi (rad)',ylabel='Principal Log projection (rad)',title='Expected principal Log branch cut')
    save(fig,'near_pi_continuity')
    fig,ax=plt.subplots(figsize=(7,5),constrained_layout=True)
    ax.scatter(arr['train_positions'][:,0],arr['train_positions'][:,1],s=15,label='TRAIN');ax.scatter(arr['validation_positions'][:,0],arr['validation_positions'][:,1],s=22,label='validation');lo=np.array(cfg['normalizer']['train_min_m']);hi=np.array(cfg['normalizer']['train_max_m']);ax.plot([lo[0],hi[0],hi[0],lo[0],lo[0]],[lo[1],lo[1],hi[1],hi[1],lo[1]],'k--',lw=1,label='TRAIN AABB projection');ax.set(xlabel='World X (m)',ylabel='World Y up (m)',title='Data support remains anisotropic; test not used');ax.legend();save(fig,'train_validation_support')
    write('figure_manifest.json',dict(files=files,source='frozen configs, actual TRAIN/validation only and independent synthetic probes',test_used=False,network_training=False))
    print('EXPORTED',len(files),'SCIENTIFIC FIGURES',flush=True)
if __name__=='__main__':main()
