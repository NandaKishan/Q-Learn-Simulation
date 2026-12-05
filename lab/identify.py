"""Online cumulative fits from archived settings; independent synthetic verification."""
from contextlib import redirect_stdout
from functools import lru_cache
from itertools import combinations,product
import io
import sys
import zipfile
import numpy as np
from .physics import N,DIM,INPUT,LABELS,waves

sys.path.insert(0,str(INPUT))
import learn_hamiltonian_10 as original

SITES=[s for n in (1,2,3) for s in combinations(range(N),n)]
MASKS=np.array([sum(1<<i for i in s) for s in SITES])
POW4=4**np.arange(N)
CODES=[sum(a*POW4[i] for i,a in zip(s,axes)) for s in SITES for axes in product((1,2,3),repeat=len(s))]
LOOK=np.full(4**N,-1,dtype=int);LOOK[CODES]=np.arange(len(CODES))
INDEX=[np.array([i in s for i in range(N)]) for s in SITES]
SUBSETS=np.array(INDEX,dtype=int)

@lru_cache(maxsize=1)
def design():
    terms,labels=original.make_hamiltonian_basis()
    if labels!=LABELS:raise ValueError("Unexpected inverse solver labels")
    obs=original.make_observables()
    weights=np.zeros((len(obs),100)); keys=np.zeros_like(weights,dtype=int)
    for i,o in enumerate(obs):
        for j,h in enumerate(terms):
            w,p=original.i_commutator(h,o)
            if p is not None: weights[i,j]=w;keys[i,j]=LOOK[np.dot(p,POW4)]
    return LOOK[np.array(obs)@POW4],weights,keys

def walsh(counts):
    v=np.array(counts,dtype=float,copy=True)
    for i in range(N):
        chunks=v.reshape(*v.shape[:-1],-1,2,1<<i)
        left=chunks[...,0,:].copy();right=chunks[...,1,:].copy()
        chunks[...,0,:]=left+right;chunks[...,1,:]=left-right
    return v

class Accumulator:
    def __init__(self):
        self.total=np.zeros((2,4,len(CODES)))
        self.count=np.zeros(len(CODES),int)
    def add(self,basis,hist):
        # Each archived setting contributes one per-setting mean per matched observable.
        ids=LOOK[SUBSETS@(basis*POW4)]
        self.total[:,:,ids]+=walsh(hist)[:,:,MASKS]/hist.sum(axis=-1,keepdims=True)
        self.count[ids]+=1
    def fit(self,times):
        obs,w,keys=design()
        usable=(self.count[obs]>0)&np.all((w==0)|(self.count[keys]>0),axis=1)
        tr=self.total/np.maximum(self.count,1)
        integrated=np.trapezoid(tr,x=times,axis=1)
        m=(integrated[:,keys[usable]]*w[usable]).reshape(-1,100)
        rhs=(tr[:,-1,obs[usable]]-tr[:,0,obs[usable]]).reshape(-1)
        c,_,rank,s=np.linalg.lstsq(m,rhs,rcond=1e-10)
        return c,dict(rows=len(rhs),rank=int(rank),coverage=int((self.count>0).sum()),
                condition=float(s[0]/s[-1]) if rank==100 else None,
                residual=float(np.linalg.norm(m@c-rhs)),coefficients=c.tolist())

def archived(emit):
    with redirect_stdout(io.StringIO()),zipfile.ZipFile(INPUT/"state1_2.zip") as z:
        data=np.stack([original.load_state(z,k) for k in ("state1","state2")])
        bases=original.infer_bases(*data)
    acc=Accumulator();history=[]
    for k,basis in enumerate(bases):
        hist=np.array([[np.bincount(s.astype(int),minlength=DIM) for s in state] for state in data[:,k]])
        acc.add(basis,hist)
        if (k+1)%25==0:
            c,metrics=acc.fit(original.TIME_S)
            metrics.update(settings=k+1,shots=(k+1)*2*4*200)
            history.append(metrics);emit("identify",metrics)
    if history[-1]["rank"]!=100:raise ValueError("Full fit lost rank")
    return c,bases,history

def rotate_measurement(v,basis):
    # Apply H for X measurements, H S† for Y; array dimension -1 represents bit 0.
    v=v.copy()
    for i,a in enumerate(basis):
        if a==3:continue
        pair=v.reshape(*v.shape[:-1],-1,2,1<<i)
        low=pair[...,0,:].copy();high=pair[...,1,:].copy()
        if a==2: high*=-1j
        pair[...,0,:]=(low+high)/np.sqrt(2)
        pair[...,1,:]=(low-high)/np.sqrt(2)
    return abs(v)**2

def remeasure(c,bases,shots,rng):
    # Independent Z/X/Y measurements at short spacings reduce quadrature bias.
    times=np.linspace(0,.0006,4)
    v=np.stack([waves(c,s,times[-1],4) for s in ("state1","state2")])
    acc=Accumulator()
    for basis in bases:
        p=rotate_measurement(v,basis)
        hist=np.array([[rng.multinomial(shots,row/row.sum()) for row in prep] for prep in p])
        acc.add(basis,hist)
    fitted,metrics=acc.fit(times)
    metrics.update(shots_per_setting=shots,time_us=(times*1e6).tolist(),coefficient_rmse=float(np.sqrt(np.mean((fitted-c)**2))))
    return fitted,metrics
