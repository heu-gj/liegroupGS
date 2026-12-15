"""Same-origin-curvature scalar controls for D; not performance tuning."""
import json,torch
from torch import nn
from ms_se3_deeplie_v1.metrics import pseudo_huber
from .common import CODE,OUT,write,values,cpu_setup
from .mechanisms import StudyMechanism
from .experiments import samples,derivatives,D

class MatchedControl(nn.Module):
    kind='mixture'
    def __init__(self,cfg,robust):
        super().__init__();self.base=StudyMechanism('D_integrated_bands',cfg);self.robust=robust
        self.name='origin_matched_single_Huber' if robust else 'origin_matched_single_SPD';self.labels=['single']
    def own_losses(self,x):
        q=(x/self.base.scales[1]).square().sum(-1,keepdim=True)
        return pseudo_huber(q) if self.robust else q
    def gates(self,x):return torch.ones_like(x[...,:1])
    def loss_terms(self,x):return self.own_losses(x)

def main():
    cpu_setup();cfg=json.loads((CODE/'study_config.json').read_text());X,meta=samples(cfg);data=[]
    for robust in [False,True]:
        m=MatchedControl(cfg,robust);terms,g,J,H,own,gate=derivatives(m,X)
        rows=[]
        for i,info in enumerate(meta):
            rows.append({**info,'loss':float(terms[i].sum()),'gradient':values(J[i,0]),
                         'radial_gradient':float(J[i,0]@(X[i]/D)),
                         'Hessian_eigenvalues':values(torch.linalg.eigvalsh(H[i,0]))})
        H0=torch.func.hessian(lambda y:m.loss_terms(y*D).sum())(torch.zeros(6))
        data.append({'name':m.name,'rows':rows,'origin_Hessian':values(H0),
                     'max_abs_origin_Hessian_error_vs_D':float((H0-torch.func.hessian(lambda y:StudyMechanism('D_integrated_bands',cfg).loss_terms(y*D).sum())(torch.zeros(6))).abs().max())})
    write('origin_matched_controls.json',{'rows':data,'purpose':'Exclude a global curvature rescaling explanation; D is still a single separable multi-transition nonlinear robust penalty, not novel pose information.',
          'tail_tradeoff':'D has positive quadratic tail betaL*q; pseudo-Huber has linear residual tail and bounded influence along a ray. D is not automatically more outlier robust.'})
if __name__=='__main__':main()
