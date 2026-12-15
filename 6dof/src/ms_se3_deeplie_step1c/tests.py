"""Independent Phase 1 tests, no optimizer steps or test-set access."""
import json,math,unittest,traceback
import torch
from ms_se3_deeplie_v1.se3_ops import (se3_exp,se3_log,inverse,adjoint,hat6,relative_left,relative_right)
from ms_se3_deeplie_v1.analytical import AnalyticalSE3Representation
from ms_se3_deeplie_ms_study.mechanisms import StudyMechanism
from .common import setup,config,write,OUT,CODE,ROOT,check_lock,scales,sha
from .losses import Aggregation,bands,gates,control_calibration
from .model import Predictor
from .data import generate,features,ID_GROUPS,leakage_report,persist
from .metrics import errors
CFG=None;DETAILS={}

class Tests(unittest.TestCase):
    def test_01_group_and_algebra(self):
        rep=AnalyticalSE3Representation();mx=0.
        for x in [torch.zeros(6),torch.ones(6)*1e-9,torch.tensor([math.pi-1e-5,0.,0.,.4,.2,-.1]),torch.tensor([.3,-.2,.4,.5,.8,-.2])]:
            a=se3_exp(x);b=se3_exp(torch.tensor([-.4,.5,.2,.7,-.3,.2]));I=torch.eye(4)
            for u,v in [(se3_exp(se3_log(a)),a),(se3_exp(x),torch.matrix_exp(hat6(x))),
                        (a@inverse(a),I),(relative_left(a,b)@a,b),(a@relative_right(a,b),b),
                        (a@b@inverse(a),se3_exp(adjoint(a)@se3_log(b))),
                        (rep.act(relative_left(a,b),rep.encode(a)),rep.encode(b)),
                        (rep.act(relative_right(a,b),rep.encode(a),action='right'),rep.encode(b))]:
                mx=max(mx,float((u-v).abs().max()))
        self.assertLess(mx,1e-9);DETAILS['max_group_error']=mx
        a=se3_exp(torch.tensor([.3,0.,0.,0.,.4,0.]));b=se3_exp(torch.tensor([0.,.4,0.,.2,0.,0.]))
        self.assertGreater(float((a@b-b@a).norm()),.01)
    def test_02_loss_autograd(self):
        out={}
        for name in CFG['models']:
            m=Aggregation(name,CFG);x=torch.tensor([.15,-.08,.1,.12,-.04,.09],requires_grad=True)
            self.assertTrue(torch.autograd.gradcheck(m,(x,),atol=2e-6,rtol=2e-4))
            self.assertTrue(torch.autograd.gradgradcheck(m,(x,),atol=2e-6,rtol=2e-4))
            f=lambda u:m(u*scales(CFG));z=x/scales(CFG);eps=1e-5
            J=torch.autograd.functional.jacobian(f,z)
            fd=torch.stack([(f(z+torch.eye(6)[i]*eps)-f(z-torch.eye(6)[i]*eps))/(2*eps) for i in range(6)])
            self.assertTrue(torch.allclose(J,fd,atol=2e-6,rtol=2e-4));out[name]=float((J-fd).abs().max())
        DETAILS['loss_FD_errors']=out
    def test_03_frozen_source_reproduction(self):
        cfg=json.loads((ROOT/'6dof/src/ms_se3_deeplie_ms_study/study_config.json').read_text())
        old=StudyMechanism('D_integrated_bands',cfg);new=Aggregation('D',CFG);mx=0.
        for x in [torch.zeros(6),torch.ones(6)*1e-9,torch.tensor([.2,-.1,.1,.2,.05,-.1]),torch.tensor([2.,-.5,.2,1.6,-.7,.4])]:
            a=lambda u:old.from_twist(u)['loss'];b=lambda u:new(u)
            for aa,bb in [(a(x),b(x)),(torch.autograd.functional.jacobian(a,x),torch.autograd.functional.jacobian(b,x)),(torch.autograd.functional.hessian(a,x),torch.autograd.functional.hessian(b,x))]:
                mx=max(mx,float((aa-bb).abs().max()))
        self.assertLess(mx,1e-9);DETAILS['D_historical_value_gradient_Hessian_error']=mx
    def test_04_origin_reference_matching_and_spd(self):
        a=Aggregation('D',CFG);b=Aggregation('control',CFG);z=torch.zeros(6)
        ha=torch.autograd.functional.hessian(lambda u:a(u*scales(CFG)),z)
        hb=torch.autograd.functional.hessian(lambda u:b(u*scales(CFG)),z)
        self.assertTrue(torch.allclose(ha,2*torch.eye(6),atol=1e-12));self.assertTrue(torch.allclose(ha,hb,atol=1e-12))
        for m in [a,b]:self.assertEqual(m.check_spd()['condition'],1.)
        DETAILS['matching']=control_calibration(CFG);DETAILS['origin_Hessian_normalized']=ha.tolist()
    def test_05_integral_derivatives(self):
        mx=0.
        for a,b in [CFG['D']['rotation_ab'],CFG['D']['translation_ab']]:
            for q in [0.,1e-10,1e-5,.1,1.,10.,100.]:
                x=torch.tensor(q)
                j=torch.autograd.functional.jacobian(lambda u:bands(u,a,b),x)
                mx=max(mx,float((j-gates(x,a,b)).abs().max()))
        self.assertLess(mx,1e-10);DETAILS['Fprime_gate_error']=mx
    def test_06_data_no_label_leakage(self):
        d=generate(CFG,ID_GROUPS,12,81231,'unit_train');e=generate(CFG,ID_GROUPS,12,81232,'unit_val')
        initial=features(d['observations'],scales(CFG));d['target']=d['target'].flip(0)
        self.assertTrue(torch.equal(initial,features(d['observations'],scales(CFG))))
        DETAILS['unit_leakage']=leakage_report({'train':d,'val':e})
        identity_err=errors(d['target'],d['observations'][:,0])
        self.assertGreater(float(identity_err['joint'].mean()),.01)
    def test_07_reproducible_capacity_and_batches(self):
        a=Predictor(CFG,6101);b=Predictor(CFG,6101)
        self.assertEqual(a.signature(),b.signature());self.assertEqual(a.count(),b.count())
        gen1=torch.Generator().manual_seed(6101+100000);gen2=torch.Generator().manual_seed(6101+100000)
        self.assertTrue(torch.equal(torch.randint(0,3072,(600,96),generator=gen1),torch.randint(0,3072,(600,96),generator=gen2)))
        d=generate(CFG,ID_GROUPS,2,81233,'repro');dd=generate(CFG,ID_GROUPS,2,81233,'repro')
        self.assertTrue(torch.equal(d['features'],dd['features']))
        self.assertTrue(torch.equal(a(d['features'],d['observations'][:,0]),d['observations'][:,0]))
        DETAILS['capacity']=dict(parameters=a.count(),linear_MACs=a.linear_MACs(),same_initialization=True)
    def test_08_physical_prediction_backprop(self):
        d=generate(CFG,ID_GROUPS,2,81234,'unit_grad');a=Predictor(CFG,6101)
        from .metrics import residual
        for name in CFG['models']:
            a.zero_grad(set_to_none=True);p=a(d['features'],d['observations'][:,0])
            Aggregation(name,CFG)(residual(d['target'],p)).mean().backward()
            self.assertTrue(all(x.grad is not None and torch.isfinite(x.grad).all() for x in a.parameters()))
    def test_09_fd_right_pose(self):
        a=se3_exp(torch.tensor([.4,-.2,.1,.3,.2,-.1]));p=a@se3_exp(torch.tensor([.2,.1,-.3,.2,-.1,.05]))
        from .metrics import residual
        rows=[]
        for name in CFG['models']:
            m=Aggregation(name,CFG);f=lambda u:m(residual(a[None],(p@se3_exp(u*scales(CFG)))[None])).sum()
            x=torch.zeros(6);J=torch.autograd.functional.jacobian(f,x);eps=1e-5
            fd=torch.stack([(f(x+torch.eye(6)[i]*eps)-f(x-torch.eye(6)[i]*eps))/(2*eps) for i in range(6)])
            self.assertTrue(torch.allclose(J,fd,atol=2e-6,rtol=2e-4));rows.append(dict(name=name,max_error=float((J-fd).abs().max())))
        DETAILS['right_pose_FD']=rows

def main():
    global CFG
    setup();check_lock();CFG=config()
    result=unittest.TestResult();unittest.defaultTestLoader.loadTestsFromTestCase(Tests).run(result)
    report=dict(passed=result.wasSuccessful(),tests_run=result.testsRun,
        errors=[dict(test=str(t),traceback=s) for t,s in result.errors],failures=[dict(test=str(t),traceback=s) for t,s in result.failures],details=DETAILS,optimizer_steps=0)
    write(OUT/'phase1_unit_tests.json',report);print(json.dumps(report,indent=2),flush=True)
    if not result.wasSuccessful():raise AssertionError('Phase1 failed, no training allowed')
    data={}
    for name,seed in [('train',CFG['data']['train_seed']),('val',CFG['data']['val_seed'])]:
        data[name]=generate(CFG,ID_GROUPS,CFG['data'][name+'_per_group'],seed,name);persist(OUT/'datasets',name,data[name])
    write(OUT/'train_val_leakage.json',leakage_report(data))
    sources={str(p.relative_to(ROOT)):sha(p) for folder in [ROOT/'6dof/src/ms_se3_deeplie_v1',ROOT/'6dof/src/ms_se3_deeplie_ms_study'] for p in folder.glob('*') if p.is_file()}
    write(OUT/'historical_source_audit.json',dict(source_hashes=sources,D_formula_verified=True,
          prior_test_results=dict(step1B=21,step1B1=10),read_only_imports=True,torch_version=torch.__version__))
if __name__=='__main__':main()
