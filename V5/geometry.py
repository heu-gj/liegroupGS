"""V5.1. c2w, OpenCV camera axes, z depth. Twists in [translation, rotation] order."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import uniform_filter, map_coordinates


def skew(v):
    x, y, z = np.moveaxis(v, -1, 0)
    o = x*0
    return np.stack((o,-z,y,z,o,-x,-y,x,o),-1).reshape(v.shape+(3,))


def exp6(x):
    v, w = x[..., :3], x[..., 3:]
    a = np.linalg.norm(w, axis=-1)[..., None, None]
    W = skew(w)
    J = (np.eye(3) + 0.5*np.sinc(a/(2*np.pi))**2*W +
         np.where(a<1e-4, 1/6-a*a/120, (a-np.sin(a))/np.maximum(a**3,1e-18))*(W@W))
    T = np.broadcast_to(np.eye(4), x.shape[:-1]+(4,4)).copy()
    T[..., :3,:3] = Rotation.from_rotvec(w.reshape(-1,3)).as_matrix().reshape(W.shape)
    T[..., :3,3] = (J@v[...,None])[...,0]
    return T


def adj(T):
    R = T[..., :3,:3]
    return np.concatenate((np.concatenate((R, skew(T[..., :3,3])@R),-1),
                           np.concatenate((R*0,R),-1)), -2)


def sim3(T, ref):
    """Fit using source centers only. Return aligned c2w and scale."""
    x, y = T[:,:3,3], ref[:,:3,3]
    a, b = x-x.mean(0), y-y.mean(0)
    u,s,v = np.linalg.svd(b.T@a)
    if s[1] < 1e-10:
        raise ValueError('near-collinear trajectory: Sim(3) unstable')
    d = np.array([1.,1.,np.linalg.det(u@v)])
    R = (u*d)@v
    scale = (s@d)/(a*a).sum()
    A = T.copy()
    A[:,:3,:3] = R@T[:,:3,:3]
    A[:,:3,3] = scale*a@R.T+y.mean(0)
    return A, scale, R, y.mean(0)-scale*R@x.mean(0)


def check(z):
    T, K, dep, rgb = (z[k] for k in ('c2w','K','depth','rgb'))
    n,h,w = dep.shape
    if T.shape!=(n,4,4) or K.shape!=(n,3,3) or rgb.shape!=(n,h,w,3) or n<4:
        raise ValueError('expected c2w[N,4,4], K[N,3,3], depth[N,H,W], rgb[N,H,W,3]')
    if rgb.dtype!=np.uint8 or not all(np.isfinite(x).all() for x in (T,K,dep)):
        raise ValueError('nonfinite inputs or rgb not uint8')
    if np.any(K[:,(0,1),(0,1)]<=0) or np.median(dep)<=0:
        raise ValueError('invalid intrinsics/depth')
    np.testing.assert_allclose(np.linalg.det(T[:,:3,:3]),1,atol=1e-3)
    np.testing.assert_allclose(T[:,:3,:3].transpose(0,2,1)@T[:,:3,:3],np.tile(np.eye(3),(n,1,1)),atol=1e-3)


def lift(uv, z, K):
    return np.concatenate(((uv-K[...,None,:2,2])/K[...,None,(0,1),(0,1)],
                           np.ones_like(uv[...,:1])), -1)*z[...,None]


def corners(images):
    n,h,w = images.shape
    dy,dx = np.gradient(images, axis=(1,2))
    avg = lambda x: uniform_filter(x,(1,5,5))
    xx,yy,xy = avg(dx**2),avg(dy**2),avg(dx*dy)
    score = (xx*yy-xy**2)/(xx+yy+1e-7)
    sy,sx = (h-16)//8,(w-16)//12
    sub = score[:,8:8+8*sy,8:8+12*sx]
    idx = sub.reshape(n,8,sy,12,sx).transpose(0,1,3,2,4).reshape(n,96,-1).argmax(2)
    return np.stack([8+sx*(np.arange(96)%12)+idx%sx,8+sy*(np.arange(96)//12)+idx//sx],-1)


def proj(P,K):
    return P[...,:2]/np.maximum(P[...,2:3],1e-6)*K[...,None,(0,1),(0,1)]+K[...,None,:2,2]


def patches(im,xy):
    off=np.stack(np.meshgrid(np.arange(-2,3),np.arange(-2,3)),axis=-1).reshape(-1,2)
    q=xy[...,None,:]+off
    a=map_coordinates(im, [q[...,1],q[...,0]],order=1,mode='nearest')
    return a-a.mean(-1,keepdims=True)


def match(src, dst, x, y):
    """Local 5x5 patch search with a subpixel soft argmin."""
    ref = patches(src,x)
    offsets=np.stack(np.meshgrid(np.arange(-2,3),np.arange(-2,3)),axis=-1).reshape(-1,2)
    for radius in (2.,.5):
        cand = y[:,None]+radius*offsets
        cost = ((patches(dst,cand)-ref[:,None])**2).mean(-1)
        prob = np.exp(-(cost-cost.min(1,keepdims=True))/.00045)
        y = y+radius*(prob@offsets)/prob.sum(1,keepdims=True)
    quality = ref.var(-1)/(ref.var(-1)+.001)/(1+cost.min(1)/.003)
    return y,quality


def observe(z,T):
    """Adaptive directed graph. No labels enter the correspondence search."""
    gray=z['rgb'].astype(float).mean(3)/255
    K,dep=z['K'],z['depth']/np.median(z['depth'])
    n,h,w=dep.shape
    uv=corners(gray)
    f=np.arange(n)[:,None]
    depth=dep[f,uv[...,1],uv[...,0]]
    conf=np.asarray(z.get('confidence',np.ones_like(depth)),float)
    if conf.ndim>=3:
        conf=conf.reshape(n,h,w)[f,uv[...,1],uv[...,0]]
    conf=np.clip(conf/np.maximum(np.median(conf),1e-5),0,2)
    token=z.get('tokens',np.zeros((n,1))).reshape(n,-1,z['tokens'].shape[-1] if 'tokens' in z else 1)[:,0].astype(float)
    token-=token.mean(0)
    token/=np.maximum(np.linalg.norm(token,axis=1,keepdims=True),1e-8)
    X=lift(uv,depth,K)
    inv=np.linalg.inv(T)
    edges=[]
    for i in range(n):
        candidates=[]
        for j in range(max(0,i-12),min(i+13,n)):
            if i==j: continue
            G=inv[j]@T[i]
            q=X[i]@G[:3,:3].T+G[:3,3]
            yy=proj(q,K[j])
            inside=((yy>8)&(yy<[w-9,h-9])).all(1)&(q[:,2]>.02)&(depth[i]>.02)
            dz=map_coordinates(dep[j],[yy[:,1],yy[:,0]],order=1,mode='nearest')
            rel=np.abs(dz-q[:,2])/np.maximum(q[:,2],.02)
            valid=inside&(rel<.12)
            par=np.linalg.norm(np.cross(q,G[:3,3]),axis=-1)/np.maximum((q*q).sum(-1),.001)
            score=(valid*(.1+.9*np.minimum(par/.08,1))).mean()
            candidates.append((score,j,valid,yy,rel))
        extra=0
        for score,j,valid,yy,rel in sorted(candidates,reverse=True):
            if abs(i-j)>1:
                if score<.05 or extra>=4: continue
                extra+=1
            if valid.sum()<6: continue
            y,q=match(gray[i],gray[j],uv[i,valid],yy[valid])
            back,_=match(gray[j],gray[i],y,uv[i,valid].astype(float))
            fb=np.linalg.norm(back-uv[i,valid],axis=-1)
            weights=np.zeros(96)
            weights[valid]=q*conf[i,valid]/(1+(fb/1.5)**2)/(1+(rel[valid]/.06)**2)
            if weights.sum()<.15: continue
            target=np.zeros_like(yy)
            target[valid]=y
            edges.append((i,j,X[i],target,weights,token[i]@token[j]))
    if not edges: raise ValueError('no valid image correspondences')
    return tuple(np.array(x) for x in zip(*edges))


def equations(T,K,edges):
    i,j,X,target,w,sim=edges
    G=np.linalg.inv(T)[j]@T[i]
    R=G[:,:3,:3]
    q=X@R.transpose(0,2,1)+G[:,None,:3,3]
    err=target-proj(q,K[j])
    z=np.maximum(q[...,2:],.02)
    P=np.zeros(q.shape+(2,)).swapaxes(-1,-2)
    P[...,:2]=np.eye(2)
    P[...,2]=-q[...,:2]/z
    P*=K[j][:,None,(0,1),(0,1)][...,None]/z[...,None]
    A=P@R[:,None]
    J=np.concatenate([A,-A@skew(X),-P,P@skew(q)],axis=-1)
    valid=(q[...,2]>.02)&(w>0)
    J[~valid]=0
    err[~valid]=0
    w=w*valid/(1+(err**2).sum(-1)/6.25)
    return J,err,w


def refine(T,K,edges,rounds=3):
    i,j=edges[:2]
    n=len(T)
    for damp in (0.05,0.025,0.0125)[:rounds]:
        J,y,w=equations(T,K,edges)
        a=J.reshape(len(i),-1,12)
        b=(J*w[...,None,None]).reshape(len(i),-1,12).transpose(0,2,1)
        H=b@a
        g=(b@y.reshape(len(i),-1,1))[...,0]
        M=np.zeros((n,6,n,6))
        r=np.zeros((n,6))
        for p,m in enumerate((i,j)):
            np.add.at(r,m,g[:,6*p:6*p+6])
            for q,l in enumerate((i,j)):
                np.add.at(M,(m,slice(None),l,slice(None)),H[:,6*p:6*p+6,6*q:6*q+6])
        M=M.reshape(n*6,n*6)
        d=np.maximum(np.diag(M),100.)
        jump=np.linalg.solve(M+damp*np.diag(d),r.ravel()).reshape(n,6)
        T=T@exp6(jump/np.maximum(1,np.linalg.norm(jump,axis=1,keepdims=True)/.015))
    return T
