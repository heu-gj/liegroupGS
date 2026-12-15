"""Independent mechanism tests; no training or historical imports."""
import copy
import math
import unittest
import torch
from ms_se3_deeplie_v1 import *
from ms_se3_deeplie_v1.se3_ops import hat6,inverse,from_rt
from ms_se3_deeplie_v1.analytical import vec
from ms_se3_deeplie_v1.metrics import PositiveDefiniteMetric,pseudo_huber
from ms_se3_deeplie_v1.local_geometry import covariance_statistics

CONFIG=None

class CoreTests(unittest.TestCase):
    def setUp(self):
        self.x=torch.tensor([.3,-.2,.1,.1,.2,-.1],dtype=torch.float64)
        self.y=torch.tensor([-.1,.3,.2,-.2,.1,.3],dtype=torch.float64)
        self.I=torch.eye(4,dtype=torch.float64)

    def close(self,a,b,atol=1e-10,rtol=1e-10):
        self.assertTrue(torch.allclose(a,b,atol=atol,rtol=rtol),float((a-b).abs().max()))

    def test_01_exp_log_roundtrip(self):
        for x in [torch.zeros_like(self.x),self.x,self.x*1e-9]:
            self.close(se3_log(se3_exp(x)),x)
            self.close(se3_exp(x),torch.matrix_exp(hat6(x)))

    def test_02_group_composition(self):
        rep=AnalyticalSE3Representation();a,b=se3_exp(self.x),se3_exp(self.y)
        self.close(rep.motion_matrix(a@b),rep.motion_matrix(a)@rep.motion_matrix(b))

    def test_03_adjoint(self):
        a=se3_exp(self.x)
        self.close(a@se3_exp(self.y)@inverse(a),se3_exp(se3_adjoint(a)@self.y))

    def test_04_left_right(self):
        rep=AnalyticalSE3Representation();a,b=se3_exp(self.x),se3_exp(self.y)
        self.close(rep.act(a,rep(b)),rep(a@b))
        self.close(rep.act(a,rep(b),action='right'),rep(b@a))
        self.close(rep.motion_matrix(a@b,action='right'),rep.motion_matrix(b,action='right')@rep.motion_matrix(a,action='right'))
        self.close(rep.relative_from_codes(rep(a),rep(b)),inverse(a)@b)

    def test_05_noncommutative(self):
        a,b=se3_exp(self.x),se3_exp(self.y)
        self.assertGreater(float((a@b-b@a).abs().max()),.01)

    def test_06_small_angle_continuity(self):
        zero=torch.zeros(6,dtype=torch.float64,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(se3_exp,(zero,),atol=1e-6,rtol=1e-4))
        for scale in [1e-3,1e-6,1e-9]:
            self.close(se3_exp(self.x*scale),torch.matrix_exp(hat6(self.x*scale)))

    def test_07_pi_stability(self):
        for theta in [math.pi-1e-7,math.pi,math.pi+1e-7]:
            x=self.x.clone();x[:3]=torch.tensor([theta,0.,0.])
            t=se3_exp(x);self.close(se3_exp(se3_log(t)),t)

    def test_08_six_axis_difference(self):
        t=se3_exp(self.x);rep=AnalyticalSE3Representation()
        J=torch.autograd.functional.jacobian(lambda q:rep(t@se3_exp(q)),torch.zeros(6,dtype=torch.float64))
        for i in range(6):
            e=torch.eye(6,dtype=torch.float64)[i]*1e-6
            self.close(J[:,i],(rep(t@se3_exp(e))-rep(t@se3_exp(-e)))/(2e-6),atol=1e-8)

    def test_09_positive_metric(self):
        metric=PositiveDefiniteMetric()
        self.close(metric(),torch.eye(6,dtype=torch.float64))
        with torch.no_grad():metric.raw_lower.add_(torch.linspace(-.7,.5,21))
        self.assertGreater(float(torch.linalg.eigvalsh(metric()).min()),0.)
        with self.assertRaises(Exception):PositiveDefiniteMetric(init_matrix=torch.zeros(6,6))

    def test_10_branch_gradients_and_masks(self):
        m=MSSE3ScaleSeparated(CONFIG).double()
        x=self.x.clone().requires_grad_(True)
        out=m.from_twist(x)
        for k in range(3):
            grad=torch.autograd.grad(out['weighted_branch_loss'][k],x,retain_graph=True)[0]
            self.assertTrue(torch.isfinite(grad).all());self.assertTrue((grad.abs()>0).all())
        for k in range(3):
            mask=[True]*3;mask[k]=False
            without=m.from_twist(x,enabled=mask)['loss']
            self.close(out['loss']-without,out['weighted_branch_loss'][k])
        with self.assertRaises(ValueError):m.from_twist(x,enabled=[False]*3)

    def test_11_quadratic_equivalence(self):
        m=MSSE3DeepLie(CONFIG).double();x=self.x.clone().requires_grad_(True)
        loss=m.from_twist(x)['loss'];eq=torch.einsum('i,ij,j->',x,m.equivalent_metric(),x)
        self.close(loss,eq);self.close(torch.autograd.grad(loss,x)[0],torch.autograd.grad(eq,x)[0])

    def test_12_CPU_batch_consistency(self):
        m=MSSE3ScaleSeparated(CONFIG).double();xs=torch.stack([self.x,self.y])
        self.close(m.from_twist(xs)['loss'],torch.stack([m.from_twist(x)['loss'] for x in xs]))

    def test_13_pseudohuber_nonquadratic(self):
        m=MSSE3ScaleSeparated(CONFIG).double()
        small=m.from_twist(self.x)['loss'];large=m.from_twist(self.x*2)['loss']
        self.assertGreater(abs(float(large/(4*small))-1),.1)
        with self.assertRaises(ValueError):m.equivalent_metric()

    def test_14_hessian_formula(self):
        m=MSSE3ScaleSeparated(CONFIG).double()
        h=torch.autograd.functional.hessian(lambda x:m.from_twist(x)['loss'],self.x)
        self.close(h,m.xi_hessian(self.x),atol=1e-8)
        self.assertGreater(float(torch.linalg.eigvalsh(h).min()),0.)

    def test_15_full_origin_local_curvature(self):
        m=MSSE3ScaleSeparated(CONFIG).double();zero=torch.zeros(6,dtype=torch.float64)
        h=torch.autograd.functional.hessian(lambda x:m(self.I,se3_exp(x))['loss'],zero)
        self.close(h,2*m.local_origin_metric(),atol=1e-8)
        self.assertGreater(float(torch.linalg.eigvalsh(h).min()),0.)

    def test_16_covariance_vs_jacobian_rank(self):
        rep=AnalyticalSE3Representation();line=torch.zeros(64,6,dtype=torch.float64);line[:,3]=torch.linspace(-1,1,64)
        cov=covariance_statistics(rep(se3_exp(line)))
        self.assertEqual(cov['numeric_covariance_rank'],1)
        constant=covariance_statistics(torch.ones(37,16,dtype=torch.float64)*1.234567)
        self.assertTrue(constant['zero_variance_degenerate']);self.assertIsNone(constant['entropy_effective_rank_from_covariance_eigenvalues'])

    def test_17_metric_parameter_gradcheck(self):
        metric=PositiveDefiniteMetric()
        x=self.x
        raw=metric.raw_lower.detach().clone().requires_grad_(True)
        def function(packed):
            v=torch.where(metric.diagonal_mask,torch.nn.functional.softplus(packed)+metric.diag_floor,packed)
            l=packed.new_zeros(6,6).index_put((metric.rows,metric.cols),v)
            return x@(l@l.T+metric.epsilon*torch.eye(6,dtype=packed.dtype))@x
        self.assertTrue(torch.autograd.gradcheck(function,(raw,),atol=1e-6,rtol=1e-4))

    def test_18_pseudohuber_at_zero(self):
        u=torch.zeros(6,dtype=torch.float64,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda x:pseudo_huber(x.square().sum()),(u,),atol=1e-6))

    def test_19_CPU_float32_consistency(self):
        m=MSSE3ScaleSeparated(CONFIG).double()
        f=MSSE3ScaleSeparated(CONFIG).float()
        f.load_state_dict(m.state_dict())
        t=se3_exp(self.x);a=se3_exp(self.y)
        self.close(m(a,t)['loss'],f(a.float(),t.float())['loss'].double(),atol=2e-5,rtol=2e-5)
        self.close(se3_exp(self.x),se3_exp(self.x.float()).double(),atol=2e-7,rtol=2e-6)

    def test_20_C1_second_derivative_and_nonlinear_convexity(self):
        m=MSSE3ScaleSeparated(CONFIG).double()
        for t in [0.,1e-6,.1,1.,3.]:
            x=self.x*t
            h=m.xi_hessian(x)
            self.assertTrue(torch.isfinite(h).all())
            self.assertGreater(float(torch.linalg.eigvalsh(h).min()),0.)

    def test_21_relative_API_both_conventions(self):
        a,b=se3_exp(self.x),se3_exp(self.y)
        self.close(se3_relative(a,b,action='left')@a,b)
        self.close(a@se3_relative(a,b,action='right'),b)
        with self.assertRaises(ValueError):se3_relative(a,b,action='mixed')
