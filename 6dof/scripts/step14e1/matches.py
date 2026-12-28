"""Fixed TRAIN-only photometric correspondences. The held-out edges never enter E4."""
from itertools import combinations

import cv2
import numpy as np

from step14d.registration import features
from .paths import W, R, D, DR, train_ids, split, sha, read, write, exclusive


def correspondences(a,b,i,j):
    p,x = a
    q,y = b
    if min(len(x),len(y)) < 2:
        return np.empty((0,6))
    d,v = cv2.batchDistance(x,y,cv2.CV_32F,normType=cv2.NORM_L2SQR,K=2)
    e,u = cv2.batchDistance(y,x,cv2.CV_32F,normType=cv2.NORM_L2SQR,K=2)
    jj = v[:,0]
    ii = np.flatnonzero((d[:,0]<.64*d[:,1]) & (u[jj,0]==np.arange(len(x))) & (e[jj,0]<.64*e[jj,1]))
    return np.column_stack((np.full(len(ii),i),np.full(len(ii),j),p[ii],q[jj[ii]]))


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(401)
    cache = D/'sift_train.npz'
    assert sha(cache)==read(DR/'registration_audit.json')['raw_matches_sha256']
    source = np.load(D/'scene.npz')
    np.testing.assert_array_equal(source['ids'],train_ids())
    labels = np.repeat(np.arange(len(split()['split']['train'])),[len(ids) for _,ids in sorted(split()['split']['train'].items())])
    raw = np.load(cache)['matches']
    feat = list(map(features,source['rgb']))
    within = np.concatenate([correspondences(feat[i],feat[j],i,j) for i,j in combinations(range(len(labels)),2)
                             if labels[i]==labels[j]])
    m = np.concatenate((raw,within))
    edge = m[:,0].astype(int)*len(labels)+m[:,1].astype(int)
    starts = np.r_[0,np.flatnonzero(np.diff(edge))+1,len(m)]
    groups = []
    rejected = []
    for i,j in zip(starts,starts[1:]):
        a = m[i:j]
        if len(a)<12:
            continue
        # Consensus filtering depends only on the two RGB feature sets.
        for start in (2,4):
            _,unique = np.unique(a[:,start:start+2],axis=0,return_index=True)
            a = a[np.sort(unique)]
        if len(a)<12 or any(np.linalg.matrix_rank(x-x.mean(0))<2 for x in (a[:,2:4],a[:,4:6])):
            continue
        try:
            _,mask = cv2.findFundamentalMat(a[:,2:4].copy(),a[:,4:6].copy(),cv2.USAC_MAGSAC,1.5,.999,1000)
        except cv2.error as exc:
            rejected.append(dict(pair=a[0,:2].astype(int).tolist(),error=str(exc)))
            continue
        if mask is None or mask.sum()<10:
            continue
        groups.append(a[mask[:,0]>0])
    order = np.random.default_rng(401).permutation(len(groups))
    selected = np.concatenate([groups[j] for j in order])
    held = np.repeat(np.arange(len(order))%5==0,[len(groups[j]) for j in order])
    idx = selected[:,:2].astype(int)
    cross = labels[idx[:,0]]!=labels[idx[:,1]]
    tag = lambda mask:dict(matches=int(mask.sum()),cross=int((mask&cross).sum()),
                            cameras=int(len(np.unique(idx[mask]))),pairs=len(np.unique(idx[mask],axis=0)))
    path = W/'matches.npz'
    exclusive(path,m=selected,held=held,cross=cross)
    data = dict(rejected=rejected,sha=sha(path),raw_cross=len(raw),raw_within=len(within),fit=tag(~held),hold=tag(held),
                rule='Mutual RootSIFT ratio 0.8. At least 12 raw, 10 MAGSAC F-inliers at 1.5px. Hold every fifth pair after RNG401 permutation. No poses or depths for selection.',
                scope='Held out of E4 matching objective only. Same TRAIN images as VGGT/3DGS. Step14D registration may have used these pairs.')
    write(R/'matches.json',data)
    print(data)


if __name__=='__main__':
    main()
