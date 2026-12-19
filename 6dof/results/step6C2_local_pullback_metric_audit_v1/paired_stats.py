"""Paired crossed resampling of the fixed validation and TRAIN trajectory clusters."""
import numpy as np


def confidence(samples,alpha=.05):
    vals=samples[np.isfinite(samples)]
    if len(vals)<.95*len(samples):
        return None,None
    return tuple(map(float,np.quantile(vals,[alpha/2,1-alpha/2])))


def point_change(new,old):
    return float(new/old-1) if old>0 else None


class PairedBootstrap:
    def __init__(self,val_tracks,source_tracks,horizons,cfg):
        n=cfg['replicates']
        rng=np.random.default_rng(cfg['seed'])
        self.base=np.zeros((n,len(val_tracks)),dtype=float)
        self.motion=np.zeros((n,len(source_tracks)),dtype=float)
        for name in sorted(set(val_tracks)):
            frames=np.flatnonzero(val_tracks==name)
            for b in range(n):
                starts=rng.integers(len(frames),size=len(frames)//3)
                drawn=frames[(starts[:,None]+np.arange(3)).ravel()%len(frames)]
                self.base[b,frames]=np.bincount(drawn,minlength=len(val_tracks))[frames]
        names=sorted(set(source_tracks))
        ks=sorted(set(horizons))
        buckets={(name,k):np.flatnonzero((source_tracks==name)&(horizons==k)) for name in names for k in ks}
        for b in range(n):
            for name in rng.choice(names,size=len(names),replace=True):
                for k in ks:
                    ids=buckets[name,k]
                    draws=rng.integers(len(ids),size=len(ids))
                    self.motion[b,ids]+=np.bincount(draws,minlength=len(ids))
        assert np.all(self.base.sum(1)==len(val_tracks))
        assert np.all(self.motion.sum(1)==len(source_tracks))
        self.n=n

    def means(self,a,mask):
        if a.ndim==1:
            weights=self.base[:,mask]
            return safe_divide(weights@a[mask],weights.sum(1))
        safe=np.where(mask,a,0.)
        numerator=((self.base@safe)*self.motion).sum(1)
        denominator=((self.base@mask)*self.motion).sum(1)
        return safe_divide(numerator,denominator)

    def quantiles(self,a,mask):
        bx,mx=np.nonzero(mask)
        vals=a[bx,mx]
        order=np.argsort(vals)
        bx,mx,vals=bx[order],mx[order],vals[order]
        draws=[]
        for b in range(0,self.n,32):
            weights=self.base[b:b+32,bx]*self.motion[b:b+32,mx]
            cumulative=np.cumsum(weights,axis=1)
            total=cumulative[:,-1]
            qs=[]
            for p in (.5,.95):
                index=p*(total-1).clip(0)
                lo=np.floor(index); hi=np.ceil(index)
                low_i=np.argmax(cumulative>lo[:,None],axis=1)
                hi_i=np.argmax(cumulative>hi[:,None],axis=1)
                q=vals[low_i]+(index-lo)*(vals[hi_i]-vals[low_i])
                qs.append(np.where(total>0,q,np.nan))
            draws.append(np.stack(qs,axis=1))
        return np.concatenate(draws,axis=0).T


def safe_divide(a,b):
    return np.divide(a,b,where=b>0,out=np.full_like(a,np.nan,dtype=float))
