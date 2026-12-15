"""Explicit singular input directions for all original fixed probes; no parameter updates."""
from common import *

def main():
    setup();X,meta=fixed();J=exact_jacobian(X);rows=[]
    for i,info in enumerate(meta):
        for subset,ks in SUBSETS.items():
            A=J[i,list(ks)];_,s,vh=torch.linalg.svd(A,full_matrices=False);cut=max(1e-12,float(s[0])*1e-8)
            for k in range(len(s)):
                rows.append(dict(id=info['id'],group=info['group'],subset=subset,singular_index=k,singular_value=float(s[k]),above_rank_tolerance=bool(s[k]>cut),
                    right_singular_vector_in_u=val(vh[k]),rotation_component_norm=float(vh[k,:3].norm()),translation_component_norm=float(vh[k,3:].norm()),
                    sign_and_repeated_value_warning='Vector sign arbitrary; vectors for repeated/zero singular values not uniquely defined. This is not a new observed spatial axis.'))
    csvwrite('dominant_input_directions.csv',rows)
    # Old linear features are6D injective but all row spaces equal R6;
    # their column spaces live in the same labelled outputR6 as well.
    scales=read(ROOT/'6dof/configs/ms_se3_deeplie_v1/step1B.json')['branch_scales'];features={}
    for b,scale in zip('SML',scales):
        d=torch.tensor([math.radians(scale['rotation_deg'])]*3+[scale['translation_m']]*3);features[b]=torch.diag(D/d)
    reference=[]
    for a,b in itertools.combinations('SML',2):reference.append(dict(pair=a+b,input_row_space=subspace(features[a],features[b]),output_column_space=subspace(features[a].T,features[b].T),
        source='historical Step1B linear residual feature, not current D independent encoder'))
    write('historical_fullrank_feature_subspaces.json',dict(rows=reference,all_three_have_same_complete_R6_spaces=True,
        lesson='Six-dimensional full rank alone cannot establish complementary information. Current actual scalar outputs require separate1x6 analysis.'))
    print('DIRECTIONS_PASS',len(rows),flush=True)
if __name__=='__main__':main()
