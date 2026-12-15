"""Shared frozen geometry vs historical scale normalization; no fictitious branch SPD."""
from common import *

def normalize(M,mode):
    if mode=='raw':return M
    if mode=='trace_shape':return M/(M.trace()/len(M))
    if mode=='det_shape':return M/torch.exp(torch.linalg.slogdet(M).logabsdet/len(M))
    raise ValueError(mode)
def distances(A,B):
    ea,Ua=torch.linalg.eigh(A);assert bool((ea>0).all())
    invsqrt=(Ua*ea.rsqrt()[None])@Ua.T
    whiten=(invsqrt@B@invsqrt);eig=torch.linalg.eigvalsh((whiten+whiten.T)/2);assert bool((eig>0).all())
    return dict(AIRM=float(eig.log().norm()),normalized_Frobenius=float((A/A.norm()-B/B.norm()).norm()),
        relative_Frobenius=float((A-B).norm()/A.norm()))

def main():
    setup();agg=Aggregation('D',CFG);base=torch.diag(1/D.square())
    hs=read(ROOT/'6dof/configs/ms_se3_deeplie_v1/step1B.json')['branch_scales'];hist={}
    for branch,s in zip('SML',hs):
        d=torch.tensor([math.radians(s['rotation_deg'])]*3+[s['translation_m']]*3)
        hist[branch]=torch.diag(1/d.square())
    matrices={'current_shared_dimensionless_W':{k:agg.W for k in 'SML'},
       'current_common_D_M_metric_in_physical_xi':{k:base for k in 'SML'},
       'historical_Step1B_scale_metrics_reference_only':hist,
       'historical_metrics_in_common_dimensionless_u':{k:torch.diag(D)@M@torch.diag(D) for k,M in hist.items()}}
    rows=[];spectra=[]
    for scope,collection in matrices.items():
        for branch,M in collection.items():
            e,v=torch.linalg.eigh(M)
            spectra.append(dict(scope=scope,branch=branch,matrix=val(M),eigenvalues=val(e),eigenvectors=val(v),condition=float(e[-1]/e[0]),
                determinant=float(torch.det(M)),trace=float(M.trace()),Frobenius=float(M.norm()),normalized_spectrum=val(e/e.sum()),
                normalized_matrix=val(normalize(M,'trace_shape')),rotation_translation_cross_block=val(M[:3,3:]),
                repeated_eigenvalue_warning='Rotational and translational eigenspaces isotropic: eigenvectors inside repeated eigenspaces nonunique; identity has no preferred axes.',
                actual_D_branch_specific_parameter=False,reference_only='historical' in scope))
        for a,b in itertools.combinations('SML',2):
            for mode in ['raw','trace_shape','det_shape']:
                A=normalize(collection[a],mode);B=normalize(collection[b],mode)
                rows.append(dict(scope=scope,pair=a+b,normalization=mode,**distances(A,B),
                    eig_A=val(torch.linalg.eigvalsh(A)),eig_B=val(torch.linalg.eigvalsh(B)),
                    shared_eigenbasis=True,new_spatial_axes=False,learned=False,
                    interpretation='Same current shared matrix' if 'current' in scope else 'Historical rotation/translation calibration only; not three D-trained matrices'))
    csvwrite('spd_geometry_comparison.csv',rows)
    write('spd_geometry_details.json',dict(matrices=spectra,distances=rows,
        current_model='D has shared frozen W=I and shared D_M normalization; the three scalar bands do not each carry an independent SPD.',
        unavailable_objects=['independent trained M_S/M_M/M_L','AIRM for rank3 modal PSD','AIRM for branch Hessians not necessarily SPD'],
        historical_shape_difference_caution='theta ratios3/3, translation ratios4/4 give different R/T block weighting, so historical trace-normalized metrics are not identical. Their spatial eigenspaces are shared, and none is an independently learned D geometry.'))
    print('SPD_GEOMETRY_PASS',flush=True)
if __name__=='__main__':main()
