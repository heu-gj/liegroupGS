"""Independent CPU Step1B architecture validation, with persisted stage failures."""
from __future__ import annotations
import hashlib,importlib.util,json,math,os,platform,sys,traceback,unittest
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/MS_SE3_DeepLie/step1B'
CFG=ROOT/'configs/ms_se3_deeplie_v1/step1B.json'
sys.path.insert(0,str(ROOT/'src'))
from ms_se3_deeplie_v1 import *
from ms_se3_deeplie_v1.analytical import vec
from ms_se3_deeplie_v1.lie_generators import homogeneous_generators,structure_constants,relation_errors
from ms_se3_deeplie_v1.se3_ops import inverse,adjoint,hat6,relative_left,relative_right
from ms_se3_deeplie_v1.synthetic import motion_cases
from diagnostics import (local_geometry_report,effective_rank_report,quadratic_equivalence_report,
                         synthetic_report,gradients_report,checkpoint_report,fresh_models,error)


def write(path,data):
    with path.open('w') as f:
        json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())


def algebra_report():
    rep=AnalyticalSE3Representation();h=homogeneous_generators();g=rep.generators()
    rows=relation_errors(h);encoded=relation_errors(g)
    return {'passed':max(r['max_abs_error'] for r in rows+encoded)<1e-10,
            'twist_order':['rx','ry','rz','tx','ty','tz'],'H_6x4x4':h.tolist(),'G_6x16x16':g.tolist(),
            'structure_constants':structure_constants().tolist(),'each_36_homogeneous_bracket':rows,
            'each_36_encoded_bracket':encoded,'max_abs_error':max(r['max_abs_error'] for r in rows+encoded),
            'scales_never_modify_generators':True}


def group_report(cfg):
    rep=AnalyticalSE3Representation();rows=[]
    for sample in motion_cases(cfg['seed']):
        a,b=sample['T_ref'],sample['T'];g=relative_left(a,b);h=relative_right(a,b)
        errors={'left_equivariance':error(rep.act(g,rep(a)),rep(b)),
                'right_equivariance':error(rep.act(h,rep(a),action='right'),rep(b)),
                'left_group_homomorphism':error(rep.motion_matrix(g@h),rep.motion_matrix(g)@rep.motion_matrix(h)),
                'right_group_antihomomorphism':error(rep.motion_matrix(g@h,action='right'),rep.motion_matrix(h,action='right')@rep.motion_matrix(g,action='right')),
                'inverse':error(rep.motion_matrix(inverse(g))@rep.motion_matrix(g),torch.eye(16)),
                'relative_recovery_right':error(rep.relative_from_codes(rep(a),rep(b)),h),
                'relative_recovery_left':error(rep.relative_from_codes(rep(a),rep(b),action='left'),g),
                'Adjoint':error(a@se3_exp(se3_log(h))@inverse(a),se3_exp(adjoint(a)@se3_log(h))),
                'Exp_Log':error(se3_exp(se3_log(h)),h),
                'Exp_vs_matrix_exp':error(se3_exp(se3_log(h)),torch.matrix_exp(hat6(se3_log(h))))}
        rows.append({'sample':sample['id'],'group':sample['group'],'errors':errors})
    corners=[]
    for theta in [0.,1e-10,1e-5,math.pi-1e-7,math.pi,math.pi+1e-7,2*math.pi]:
        x=torch.tensor([theta,0.,0.,.1,.2,-.1]);t=se3_exp(x)
        corners.append({'theta_rad':theta,'matrix_roundtrip_error':error(se3_exp(se3_log(t)),t),
                        'Exp_vs_matrix_exp_error':error(t,torch.matrix_exp(hat6(x)))})
    maxima={k:max(r['errors'][k] for r in rows) for k in rows[0]['errors']}
    return {'passed':max(maxima.values())<1e-10 and all(r['matrix_roundtrip_error']<1e-10 for r in corners),
            'rows':rows,'corner_cases':corners,'max_errors':maxima,'vectorization':'column-major: vec(T)=T.T.reshape(16)',
            'Log_pi_cut':'exact pi matrix roundtrip tested; no unique or global derivative at pi promised'}


def branch_report(cfg):
    m=MSSE3DeepLie(cfg).double();sep=MSSE3ScaleSeparated(cfg).double()
    x=torch.tensor([.3,-.2,.1,.2,-.1,.2],requires_grad=True);out=m.from_twist(x)
    rows=[]
    for k,metric in enumerate(m.metrics):
        W=metric();eig=torch.linalg.eigvalsh(W)
        pg=torch.autograd.grad(out['weighted_branch_loss'][k],metric.raw_lower,retain_graph=True)[0]
        xg=torch.autograd.grad(out['weighted_branch_loss'][k],x,retain_graph=True)[0]
        rows.append({'branch':cfg['branch_scales'][k]['name'],'D_diagonal_rad_m':m.coordinate_scales[k].tolist(),
                     'dimensionless_W':W.tolist(),'W_eigenvalues':eig.tolist(),'physical_A':m.physical_metrics()[k].tolist(),
                     'raw_loss':float(out['branch_loss'][k]),'weighted_loss':float(out['weighted_branch_loss'][k]),
                     'xi_gradient_rad_m':xg.tolist(),'parameter_grad_norm':float(pg.norm()),
                     'enabled':bool(m.enabled[k]),'alpha':float(m.alpha[k]),'metric_parameters':pg.numel()})
    ablations=[]
    for nonlinear,model in [(False,m),(True,sep)]:
        for mask in [[True,False,False],[False,True,False],[False,False,True],[True,True,False],[True,False,True],[False,True,True]]:
            value=model.from_twist(x,enabled=mask)
            full=model.from_twist(x)
            expected=(full['branch_loss']*model.alpha*torch.tensor(mask)).sum()
            ablations.append({'nonlinear':nonlinear,'enabled':mask,'loss':float(value['loss']),
                              'weights':value['weights'].tolist(),'no_renormalization_error':error(expected,value['loss'])})
    return {'passed':all(min(r['W_eigenvalues'])>0 for r in rows) and all(r['no_renormalization_error']<1e-12 for r in ablations),
            'branches':rows,'ablations':ablations,
            'parameterization':'W=L L^T+epsilon I; L positive softplus diagonal, packed lower-triangular offdiagonal',
            'scales_m_rad_configurable_but_fixed_this_run':True,'learnable_metric_parameters':63,'optimizer_steps':0,
            'SPD_not_global_condition_bound':'epsilon lower eigenvalue bound alone does not bound upper eigenvalues or condition number during future training'}


def unit_report(cfg):
    spec=importlib.util.spec_from_file_location('msse3_step1b_tests',ROOT/'tests/ms_se3_deeplie_v1/test_core.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);module.CONFIG=cfg
    suite=unittest.defaultTestLoader.loadTestsFromModule(module)
    result=unittest.TestResult();suite.run(result)
    return {'passed':result.wasSuccessful(),'tests_run':result.testsRun,'failures':[{'test':str(t),'traceback':s} for t,s in result.failures],
            'errors':[{'test':str(t),'traceback':s} for t,s in result.errors],
            'skipped':[str(x) for x in result.skipped],'all_tests_CPU':True,'training_steps':0}


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError("Use CUDA_VISIBLE_DEVICES='' (CPU only)")
    if (OUT/'summary.json').exists():raise FileExistsError('Preserve and archive a previous new run before another validation')
    cfg=json.loads(CFG.read_text());torch.set_default_dtype(torch.float64);torch.set_num_threads(cfg['threads']);torch.manual_seed(cfg['seed'])
    write(OUT/'architecture_config.json',cfg)
    stage='start';results={}
    tasks=[('algebra_validation',lambda:algebra_report()),('group_action_validation',lambda:group_report(cfg)),
           ('metric_branch_validation',lambda:branch_report(cfg)),('multiscale_equivalence_audit',lambda:quadratic_equivalence_report(cfg)),
           ('local_geometry_validation',lambda:local_geometry_report(cfg)),
           ('effective_rank_analysis',lambda:effective_rank_report(cfg,results['local_geometry_validation'])),
           ('synthetic_motion_diagnostics',lambda:synthetic_report(cfg)),('gradient_audit',lambda:gradients_report(cfg)),
           ('unit_test_results',lambda:unit_report(cfg)),('checkpoint_manifest',lambda:checkpoint_report(cfg,OUT))]
    try:
        for stage,fn in tasks:
            result=fn();results[stage]=result;write(OUT/f'{stage}.json',result)
            if not result['passed']:raise AssertionError(f'Failed {stage}; result persisted')
            print('PASS',stage,flush=True)
        write(OUT/'summary.json',{'status':'validation_passed_pending_written_report_and_historical_protection',
                                 'validation_passed':True,'seed':cfg['seed'],'device':'CPU','dtype':'float64',
                                 'torch_version':str(torch.__version__),'python_version':platform.python_version(),
                                 'stages_passed':list(results),'training_steps':0,'optimizer_steps':0,'GPU_used':False,
                                 'Step1C_started':False,'3DGS_run':False})
    except Exception as e:
        write(OUT/'failure.json',{'passed':False,'stage':stage,'error':repr(e),'traceback':traceback.format_exc(),
                                  'stop':'Current implementation stopped. No training/next stage.'})
        raise
if __name__=='__main__':main()
