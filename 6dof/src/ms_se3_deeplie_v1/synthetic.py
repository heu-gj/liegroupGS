"""Deterministic geometry-only fixtures, no images/trajectories/data labels."""
import math
import torch
from .se3_ops import se3_exp,se3_log,inverse


def motion_cases(seed=44921):
    gen=torch.Generator(device='cpu').manual_seed(seed)
    rows=[]
    specifications=[('small_t_small_r',.005,1.),('large_t_small_r',1.2,1.),
                    ('small_t_large_r',.005,120.),('large_t_large_r',1.2,120.),
                    ('non_y_axis',.1,45.),('coupled',.3,30.),
                    ('near_pi_below',.1,179.94270422048692),
                    ('near_pi_above',.1,180.05729577951308),
                    ('pure_translation',.2,0.),('pure_rotation',0.,45.)]
    for group,d,angle in specifications:
        for i in range(8):
            axis=torch.randn(3,generator=gen,dtype=torch.float64);axis/=axis.norm()
            if group=='non_y_axis':
                axis=torch.tensor([1.,0.,0.],dtype=torch.float64) if i%2==0 else torch.tensor([0.,0.,1.],dtype=torch.float64)
            translation=torch.randn(3,generator=gen,dtype=torch.float64);translation/=translation.norm()
            xi=torch.cat((axis*math.radians(angle),translation*d))
            anchor=se3_exp(torch.randn(6,generator=gen,dtype=torch.float64)*.3)
            h=se3_exp(xi)
            rows.append({'id':f'{group}_{i}','group':group,'T_ref':anchor,'T':anchor@h,'factors':[h]})
    for steps in [2,3,8]:
        for i in range(8):
            anchor=se3_exp(torch.randn(6,generator=gen,dtype=torch.float64)*.3)
            factors=[];net=torch.eye(4,dtype=torch.float64)
            for j in range(steps):
                axis=torch.eye(3,dtype=torch.float64)[(i+j)%3]
                xi=torch.cat((axis*(.15+.05*j),torch.randn(3,generator=gen,dtype=torch.float64)*.1))
                f=se3_exp(xi);factors.append(f);net=net@f
            rows.append({'id':f'noncommuting_{steps}_{i}','group':f'noncommuting_{steps}',
                         'T_ref':anchor,'T':anchor@net,'factors':factors})
    for i in range(24):
        direction=torch.randn(3,generator=gen,dtype=torch.float64);direction/=direction.norm()
        theta=float(torch.rand((),generator=gen))*math.radians(165)
        magnitude=[.005,.05,.2,.8,2.][i%5]
        xi=torch.cat((direction*theta,torch.randn(3,generator=gen,dtype=torch.float64)*magnitude))
        anchor=se3_exp(torch.randn(6,generator=gen,dtype=torch.float64)*.4)
        h=se3_exp(xi)
        rows.append({'id':f'random_{i}','group':'random_scale_mixture','T_ref':anchor,'T':anchor@h,'factors':[h]})
    return rows


def covariance_populations(seed=44923,n=256):
    gen=torch.Generator(device='cpu').manual_seed(seed)
    axis=torch.randn(n,3,generator=gen,dtype=torch.float64);axis/=axis.norm(dim=-1,keepdim=True)
    angle=torch.rand(n,1,generator=gen,dtype=torch.float64)*math.pi
    v=torch.randn(n,3,generator=gen,dtype=torch.float64)*.7
    rich=torch.cat((axis*angle,v),-1)
    populations={'rich_axis_uniform_angle_uniform_NOT_Haar':rich}
    for name,length,deg in [('small',.005,1.),('medium',.2,15.),('large',1.2,120.)]:
        w=torch.randn(n,3,generator=gen,dtype=torch.float64)
        w=w/w.norm(dim=-1,keepdim=True)*torch.rand(n,1,generator=gen,dtype=torch.float64)*math.radians(deg)
        v=torch.randn(n,3,generator=gen,dtype=torch.float64)*length
        populations[name]=torch.cat((w,v),-1)
    line=torch.zeros(n,6,dtype=torch.float64);line[:,3]=torch.linspace(-1,1,n)
    populations['single_tx_trajectory']=line
    populations['constant_identity']=torch.zeros(n,6,dtype=torch.float64)
    return {name:{'input_twists':xi,'poses':se3_exp(xi)} for name,xi in populations.items()}


def amplitude_sweeps():
    rows=[]
    for d in [1e-4,.001,.005,.01,.03,.05,.1,.2,.4,.8,1.6,3.2]:
        xi=torch.zeros(6,dtype=torch.float64);xi[3]=d
        rows.append({'kind':'pure_tx','amplitude_m':d,'amplitude_deg':0.,'xi':xi})
    for deg in [.001,.01,.1,1.,3.,5.,10.,15.,30.,45.,90.,150.,179.9]:
        xi=torch.zeros(6,dtype=torch.float64);xi[0]=math.radians(deg)
        rows.append({'kind':'pure_rx','amplitude_m':0.,'amplitude_deg':deg,'xi':xi})
    for a in [.001,.01,.03,.1,.3,1.,2.,4.,8.]:
        axis=torch.tensor([1.,2.,-1.],dtype=torch.float64);axis/=axis.norm()
        xi=torch.cat((axis*a*math.radians(15),torch.tensor([1.,-.5,.2],dtype=torch.float64)*a*.2))
        rows.append({'kind':'coupled','amplitude_m':float(xi[3:].norm()),'amplitude_deg':float(xi[:3].norm())*180/math.pi,'xi':xi})
    return rows
