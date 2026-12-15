"""Independent smoke/unit suite, CPU only; run through main study runner."""
import unittest,torch,math
from .mechanisms import StudyMechanism,NAMES,partition,integral_bands
from .spd_study import spectral_box,trace_spectral
CFG=None
class StudyTests(unittest.TestCase):
    def test_01_gates_normalized(self):
        for name in NAMES:
            m=StudyMechanism(name,CFG)
            for x in [torch.zeros(6),torch.arange(6).double()/10,torch.ones(6)*4]:
                g=m.gates(x);self.assertTrue((g>=0).all());self.assertTrue(torch.allclose(g.sum(),torch.tensor(1.)))
    def test_02_integral_derivative(self):
        for q in [0.,1e-9,1e-4,.1,1.,20.]:
            x=torch.tensor(q,requires_grad=True)
            J=torch.autograd.functional.jacobian(lambda z:integral_bands(z,.25,4.),x)
            self.assertTrue(torch.allclose(J,partition(x,.25,4.),atol=1e-11,rtol=1e-11))
    def test_03_nonquadratic_D(self):
        m=StudyMechanism('D_integrated_bands',CFG);x=torch.tensor([.2,0,0,.2,0,0])
        self.assertGreater(abs(float(m.from_twist(2*x)['loss']-4*m.from_twist(x)['loss'])),.01)
    def test_04_D_radial_positive(self):
        m=StudyMechanism('D_integrated_bands',CFG)
        for amp in [.0001,.01,.1,1.,3.]:
            x=torch.tensor([.3,-.2,.1,.8,-.2,.1])*amp
            g=torch.func.jacrev(lambda y:m.from_twist(y)['loss'])(x)
            H=torch.func.hessian(lambda y:m.from_twist(y)['loss'])(x)
            self.assertGreater(float(g@x),0);self.assertGreater(float(torch.linalg.eigvalsh(H).min()),0)
    def test_05_bounds(self):
        for scale in [-12.,0.,12.]:
            H=torch.diag(torch.linspace(-scale,scale,6))
            A=spectral_box(H);B=trace_spectral(H)
            self.assertGreaterEqual(float(torch.linalg.eigvalsh(A).min()),.5-1e-10)
            self.assertLessEqual(float(torch.linalg.eigvalsh(A).max()),2+1e-10)
            self.assertAlmostEqual(float(B.trace()),6.)
            self.assertLessEqual(float(torch.linalg.cond(B)),3.)
    def test_06_constant_loss_origin(self):
        for name in NAMES:self.assertAlmostEqual(float(StudyMechanism(name,CFG).from_twist(torch.zeros(6))['loss']),0.)
    def test_07_batch(self):
        x=torch.tensor([[.1,.2,0.,.05,0.,.01],[1.,0.,.2,1.,.2,-.3]])
        for name in NAMES:
            m=StudyMechanism(name,CFG)
            self.assertTrue(torch.allclose(m.from_twist(x)['loss'],torch.stack([m.from_twist(y)['loss'] for y in x])))
    def test_08_input_guard(self):
        with self.assertRaises(TypeError):StudyMechanism('A_amplitude_gate',CFG).from_twist(torch.zeros(6,dtype=torch.float32))
    def test_09_equivalent_beta_null(self):
        m=StudyMechanism('D_integrated_bands',CFG,beta=[1.,1.,1.]);x=torch.ones(6)*.3
        self.assertTrue(torch.allclose(m.from_twist(x)['loss'],(x/m.scales[1]).square().sum()))
    def test_10_ablations(self):
        m=StudyMechanism('A_amplitude_gate',CFG);x=torch.ones(6)*.2
        mask=[1.,0.,1.]
        self.assertTrue(torch.allclose(m.ablation_terms(x,mask),m.loss_terms(x)*torch.tensor(mask)))
        with self.assertRaises(ValueError):m.ablation_terms(x,[0.,0.,0.])
