"""Procedural RGB-D fixtures. No VGGT inference. Camera estimates are artificial."""
import numpy as np
from scipy.ndimage import gaussian_filter,map_coordinates
from geometry import exp6


def scene(seed,n=32):
    rng=np.random.default_rng(seed)
    h,w=96,160
    K=np.tile(np.array([[112.,0,79.5],[0,112.,47.5],[0,0,1.]]),(n,1,1))
    y,x=np.mgrid[:h,:w]
    rays=np.stack(((x-79.5)/112.,(y-47.5)/112.,np.ones_like(y)),axis=-1)
    a=np.linspace(-1,1,n)
    gt=exp6(np.stack([a*.29,.09*np.sin(3*a),.065*a*a, .01*a,.045*a,.018*np.sin(3*a)],1))
    rgb=np.zeros((n,h,w,3),dtype='uint8')
    dep=np.zeros((n,h,w))
    for level in (4.2,2.9,2.1):
        tex=gaussian_filter(rng.random((460,460)),1.1)
        tex=np.clip((tex-.5)*2+.5,0,1)
        for b,T in enumerate(gt):
            rr=rays@T[:3,:3].T
            z=(level-T[2,3])/rr[...,2]
            X,Y,_=(rr*z[...,None]+T[:3,3]).transpose(2,0,1)
            good=np.ones((h,w),bool)
            if level==2.9: good=(X<-.15)&(abs(Y)<.55)
            if level==2.1: good=(X>.18)&(X<.88)&(Y>-.5)&(Y<.55)
            bright=map_coordinates(tex,[Y*47+227,X*47+230],order=1)
            rgb[b,good]=(bright[good,None]*np.array([205,239,255])).astype('uint8')
            dep[b,good]=z[good]
    K[:,0,0]*=1.012+rng.normal(0,.002,n)
    K[:,1,1]*=1.012+rng.normal(0,.002,n)
    noisy=gt@exp6(rng.normal(size=(n,6))*np.array([.012]*3+[.004]*3))
    D=dep*(1+rng.normal(0,.003,dep.shape))
    token=rgb.reshape(n,4,h//4,4,w//4,3).mean(axis=(2,4,5))
    return dict(rgb=rgb,c2w=noisy,depth=D,K=K,tokens=token,frame_ids=np.arange(n),
                confidence=np.ones_like(D)),gt,dep
