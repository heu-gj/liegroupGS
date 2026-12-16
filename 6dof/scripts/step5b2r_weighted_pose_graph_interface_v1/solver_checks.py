"""Regression checks for unit weights, tilted closed loops and the robust objective."""
from pathlib import Path

import numpy as np
import torch

from weighted_solver import WeightedPoseGraph, SCALE, pilot, weighted_huber
from src.cameras.se3 import se3_exp

METRICS = ('translation_ATE_RMSE_m','rotation_ATE_RMSE_deg',
           'RPE_translation_RMSE_m','RPE_rotation_RMSE_deg')
WEIGHTS = ([1,1,1], [.01,.01,100], [100,.01,.01])


def unit_weight_check(groups, graphs):
    base = pilot.STEP5A
    prior_graph = {(r['split'],r['trajectory_id']): r for r in pilot.read_csv(base/'graph_connectivity.csv')}
    prior_numeric = {(r['split'],r['trajectory_id']): r for r in pilot.read_csv(base/'jacobian_observability.csv')}
    scores = {(r['split'],r['trajectory_id']): r for r in pilot.read_csv(base/'pose_graph_trajectory_metrics.csv')}
    states = {}
    # Only motion observations enter the solve.
    for key,(ids,initial,edges) in graphs.items():
        if key[0]!='val':
            continue
        assert all(e['edge_weight']==1 for e in edges)
        graph = WeightedPoseGraph(dict(zip(ids,initial.numpy())),edges)
        X,fit = graph.solve()
        assert fit is not None
        states[key]=(graph,X,fit)
    # Validation GT is decoded after optimization and only for parity scoring.
    gt = pilot.allowed_gt(groups,'val')
    rows=[]
    with np.load(base/'observations/trajectory_results.npz',allow_pickle=False) as archive:
        for key,(graph,X,fit) in states.items():
            split,traj=key
            old_graph,old_fit,old_score=prior_graph[key],prior_numeric[key],scores[key]
            gold_poses=archive[f'{split}_{traj}_pose_graph']
            gold_chain=archive[f'{split}_{traj}_chain']
            pose_delta=float(np.max(np.abs(X-gold_poses)))
            target_cost=float(old_fit['cost'])
            cost_relative=abs(fit.cost-target_cost)/max(abs(target_cost),1e-15)
            dict_row=pilot.step5a.metrics('weighted_unit',split,traj,graph.ids,X,gt)
            deltas={k:abs(dict_row[k]-float(old_score[k])) for k in METRICS}
            chain_ok=np.array_equal(graph.initial,gold_chain)
            anchors_match=np.array_equal(X[0],gold_poses[0]) and np.array_equal(X[0],np.eye(4))
            graph_ok=(graph.ids==sorted(f['frame_id'] for f in groups[key])
                      and len(graph.used)==int(old_graph['pose_graph_used_edges'])
                      and [e['edge_id'] for e in graph.used]==[e['edge_id'] for e in graphs[key][2]])
            good=bool(fit.success and graph_ok and chain_ok and anchors_match and pose_delta<=1e-6
                      and cost_relative<=1e-6 and all(v<=1e-6 for v in deltas.values()))
            rows.append(dict(trajectory=traj,passed=good,convergence_status=int(fit.status),
                initial_chain_equal=chain_ok,anchor_frame=graph.ids[0],anchor_equal=anchors_match,
                nodes=graph.ids,edge_ids=[e['edge_id'] for e in graph.used],graph_equal=graph_ok,
                new_cost=fit.cost,historical_cost=target_cost,relative_cost_difference=cost_relative,
                max_pose_abs_difference=pose_delta,metric_abs_differences=deltas,
                metrics={k:dict_row[k] for k in METRICS}))
    assert len(rows)==3
    return dict(passed=all(r['passed'] for r in rows),parity_only=True,
                test_pose_records_decoded=0,validation_GT_optimizer_uses=0,rows=rows)


def triangle(weights, consistent=False):
    def T(x):
        return se3_exp(torch.tensor([x,0,0,0,0,0],dtype=torch.float64)).numpy()
    chain={i:T(x) for i,x in enumerate([0,.09,.18])}
    end=.18 if consistent else .24
    edges=[dict(frame_i=i,frame_j=j,T_ij_obs=T(x),edge_weight=w)
           for (i,j,x),w in zip(((0,1,.09),(1,2,.09),(0,2,end)),weights)]
    return WeightedPoseGraph(chain,edges)


def inspect_solve(graph):
    X,fit=graph.solve()
    before=graph.residual(graph.zero).reshape(-1,6)
    after=graph.residual(fit.x).reshape(-1,6)
    init=graph.objective(graph.zero)
    direct=graph.objective(fit.x)
    finite=bool(np.isfinite(X).all() and np.isfinite(after).all() and np.isfinite(fit.jac).all())
    agrees=abs(fit.cost-direct)<=1e-10*max(1.,direct)
    return dict(weights=graph.weights.tolist(),converged=bool(fit.success),finite=finite,cost_agrees=agrees,
        nfev=fit.nfev,optimality=float(fit.optimality),x_positions_m=X[:,0,3].tolist(),poses=X.tolist(),
        residual_initial=before.tolist(),residual_final=after.tolist(),
        norm_initial=np.linalg.norm(before,axis=1).tolist(),norm_final=np.linalg.norm(after,axis=1).tolist(),
        initial_cost=init,scipy_final_cost=fit.cost,direct_final_cost=direct)


def synthetic_check():
    conflict=[inspect_solve(triangle(w)) for w in WEIGHTS]
    consistent=[inspect_solve(triangle(w,consistent=True)) for w in WEIGHTS]
    # All solutions are within the quadratic Huber region. Use the exact weighted LS solution as an oracle.
    B=np.array([[1,0],[-1,1],[0,1]],float)
    z=np.array([.09,.09,.24])
    analytical_errors=[]
    for w,result in zip(WEIGHTS,conflict):
        W=np.diag(w)
        exact=np.linalg.solve(B.T@W@B,B.T@W@z)
        analytical_errors.append(float(np.max(np.abs(exact-result['x_positions_m'][1:]))))
    deltas=[float(np.max(np.abs(np.array(row['poses'])-np.array(conflict[0]['poses'])))) for row in conflict[1:]]
    dominance=[conflict[k]['norm_final'][i] < .1*conflict[0]['norm_final'][i] for k,i in [(1,2),(2,0)]]
    limit_check=[inspect_solve(triangle(w)) for w in ([1e-6,1.,1e6],[1e6,1e-6,1.],[1e-6]*3,[1e6]*3)]
    rejected={}
    for val in (0,-1,np.nan,np.inf,-np.inf,None):
        try:
            triangle([1,val,1])
        except ValueError:
            rejected[str(val)]=True
        else:
            rejected[str(val)]=False
    sane=lambda r:r['converged'] and r['finite'] and r['cost_agrees'] and r['direct_final_cost']<=r['initial_cost']+1e-12
    passed=(all(map(sane,conflict+consistent+limit_check)) and all(rejected.values())
            and all(dominance) and min(deltas)>.005 and max(analytical_errors)<1e-7
            and all(max(r['norm_final'])<1e-10 for r in consistent)
            and sum(r['direct_final_cost']<r['initial_cost']-1e-6 for r in conflict)>=2)
    return dict(passed=passed,inconsistent_loop=conflict,consistent_loop=consistent,
                max_pose_differences_vs_uniform=deltas,closed_form_position_errors_m=analytical_errors,
                high_weight_edge_reduction=dominance,positive_weight_stress_test=limit_check,
                tested_weights_range=[1e-6,1e6],invalid_weights_rejected=rejected)


def finite_differences():
    weight=np.array([.01,.7,100.])
    z=np.tile([.1,.5,.96,1.04,4.,25.],3)
    data=weighted_huber(z,weight)
    by_step=[]
    for eps in (1e-4,1e-5,1e-6):
        a,b=weighted_huber(z+eps,weight),weighted_huber(z-eps,weight)
        e1=float(np.max(np.abs((a[0]-b[0])/(2*eps)-data[1])/np.maximum(1.,np.abs(data[1]))))
        e2=float(np.max(np.abs((a[1]-b[1])/(2*eps)-data[2])/np.maximum(1.,np.abs(data[2]))))
        by_step.append(dict(step=eps,rho_prime_relative_max=e1,rho_double_prime_relative_max=e2))
    # Check a coupled 6DoF graph at a nonstationary point and away from the Huber kink.
    dtype=torch.float64
    I=np.eye(4)
    twists=torch.tensor([[.2,.08,-.01,.04,.15,.01],[.08,.12,.11,-.1,.07,.18],
                         [.36,.08,.13,-.05,.02,.25]],dtype=dtype)
    observations=se3_exp(twists).numpy()
    chain={0:I,1:observations[0],2:observations[0]@observations[1]}
    graph=WeightedPoseGraph(chain,[dict(frame_i=i,frame_j=j,T_ij_obs=Z,edge_weight=w)
        for (i,j),Z,w in zip(((0,1),(1,2),(0,2)),observations,weight)])
    x=np.array([.004,-.013,.014,.025,-.019,.011,-.015,.011,.009,-.024,.012,.031])
    r=graph.residual(x)
    zgrad=graph.loss(r*r)[1]*r
    results=[]
    for eps in (1e-4,1e-5,1e-6):
        vectors=np.eye(len(x))*eps
        J=np.stack([(graph.residual(x+d)-graph.residual(x-d))/(2*eps) for d in vectors],axis=1)
        actual=np.array([(graph.objective(x+d)-graph.objective(x-d))/(2*eps) for d in vectors])
        predicted=J.T@zgrad
        results.append(dict(step=eps,objective_gradient_relative_error=float(
            np.linalg.norm(actual-predicted)/np.linalg.norm(actual)),
            objective_gradient_max_abs=float(np.max(np.abs(actual-predicted)))))
    k=np.repeat([1.-1e-8,1.,1.+1e-8],6)
    kink=weighted_huber(k,np.ones(3))
    unit_diff=float(np.max(np.abs(weighted_huber(z,np.ones(3))[0] -
                          np.where(z<=1,z,2*np.sqrt(z)-1))))
    passed=(max(v['rho_prime_relative_max'] for v in by_step)<1e-6
            and max(v['rho_double_prime_relative_max'] for v in by_step)<1e-6
            and results[-1]['objective_gradient_relative_error']<1e-6
            and unit_diff==0. and abs(kink[1,5]-kink[1,12])<1e-7)
    return dict(passed=passed,loss_callback_checks=by_step,pose_gradient_checks=results,
                near_kink_min_distance_to_threshold=float(np.min(np.abs(np.abs(r)-1))),
                kink_rho_prime=[float(kink[1,i]) for i in (5,6,12)],
                kink_rho_double_prime=[float(kink[2,i]) for i in (5,6,12)],
                unit_huber_max_abs_difference=unit_diff)
