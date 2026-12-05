"""Frozen experimental encoder + simulator-calibrated inverse readout + local physics correction."""
import json,hashlib
from time import perf_counter_ns
from itertools import product
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import expm_multiply
from .physics import ROOT,SPIN,ZZ,PAIRS,hamiltonian,load_source
from .identify import rotate_measurement,remeasure
from .networks import weights,encoder

SCALE=np.array([140.,110.,90.])  # calibration box, rad/s
STEP=2/6
GRID=np.array(list(product(np.linspace(-1,1,7),repeat=3)))
CUBE=np.array(list(product(range(3),repeat=3)))
MODES=("Direct neural","Neural + physics","Physics grid","Previous + physics","Raw + physics","Random + physics","Direct raw","Direct random")
KINDS=("Uniform Z","Z gradient","Nearest XY")
TIME_FEATURE=np.float32(.751) # archived (750+1)/1000 convention; synthetic probe duration 750 µs
TAU=.00075
GAIN=.84
ASSETS=ROOT/"neural"/"transfer.npz"

def directions():
    d=np.zeros((3,100));d[0,:10]=1;d[1,:10]=np.linspace(-1,1,10)
    for k,(i,j) in enumerate(PAIRS):
        if j==i+1:d[2,10+k]=d[2,55+k]=1
    return d
D=directions()
NNS=[k for k,(i,j) in enumerate(PAIRS) if j==i+1]
FAR=[PAIRS.index(pair) for pair in [(0,3),(3,6),(6,9)]]
FEATURES=[(1-np.c_[SPIN,ZZ[:,NNS]])/2,(1-np.c_[SPIN,ZZ[:,NNS]])/2,(1-np.c_[SPIN,ZZ[:,FAR]])/2]
# For each basis: ten single-ion one-bit probabilities, then odd-parity probabilities.
def synthetic_probe():
    a=np.array([1.])
    for j in range(10):
        b=np.array([1.,1. if j%2==0 else 1j])/np.sqrt(2)
        a=np.kron(b,a)
    return a

class Plant:
    def __init__(self,base):
        self.base=hamiltonian(base);self.dh=[hamiltonian(row) for row in D]
        self.initial=synthetic_probe()
    def wave(self,u):
        h=self.base+sum(v*dh for v,dh in zip(u*SCALE,self.dh))
        return expm_multiply(-1j*TAU*h,self.initial,traceA=0)
    def probabilities(self,u):
        v=self.wave(u)
        p=np.array([rotate_measurement(v,np.full(10,axis)) for axis in (1,2,3)])
        return p/p.sum(axis=1,keepdims=True)

def features(prob):return np.concatenate([row@f for row,f in zip(prob,FEATURES)])
def measure(dist,uniforms):
    # Common random numbers couple equivalent probes across controller arms.
    hist=[]
    for p,u in zip(dist,uniforms):
        cdf=np.cumsum(p);cdf[-1]=1
        hist.append(np.bincount(np.searchsorted(cdf,u),minlength=1024)/len(u))
    return features(hist)

def random_weights():
    ref=weights("hamiltonian_nn_best");rng=np.random.default_rng(148)
    out={}
    for layer in ("encoder.0","encoder.2","encoder.3","encoder.5"):
        w=ref[layer+".weight"]
        if w.ndim==1:
            out[layer+".weight"]=np.ones_like(w);out[layer+".bias"]=np.zeros_like(w)
        else:
            lim=w.shape[1]**-.5
            for name in ("weight","bias"):out[layer+"."+name]=rng.uniform(-lim,lim,ref[layer+"."+name].shape).astype("f4")
    return out

def representation(x,kind):
    if kind=="raw":return x
    return encoder(x,TIME_FEATURE,None if kind=="trained" else random_weights()).astype(float)

def fit_head(x,y,kind):
    z=representation(x,kind);mean=z.mean(0);std=np.maximum(z.std(0),1e-6);u=(z-mean)/std
    # Ridge with unpenalized intercept, same rule for trained, random and raw representations.
    coef=np.linalg.solve(u.T@u+len(x)*.002*np.eye(u.shape[1]),u.T@(y-y.mean(0)))
    return {kind+"_mean":mean,kind+"_std":std,kind+"_coef":coef,kind+"_bias":y.mean(0)}

def build_assets():
    base=load_source();plant=Plant(base);rng=np.random.default_rng(49013)
    grid=np.array([features(plant.probabilities(u)) for u in GRID]).reshape(7,7,7,51)
    jac=np.stack(np.gradient(grid,STEP,axis=(0,1,2),edge_order=2),axis=-1).reshape(-1,51,3)
    x=[];y=[]
    for u in rng.uniform(-1,1,(512,3)):
        p=plant.probabilities(u)
        for shots in (256,512,1000,2000):
            x.append(measure(p,rng.random((3,shots))));y.append(u)
    x,y=np.array(x),np.array(y);params={}
    for kind in ("trained","raw","random"):params.update(fit_head(x,y,kind))
    np.savez_compressed(ASSETS,base=base,grid=grid.reshape(-1,51),jac=jac,
        calibration_seed=49013,systems=512,replicas=4,encoder_sha256=hashlib.sha256((ROOT/"upstream/models/hamiltonian_nn_best.pt").read_bytes()).hexdigest(),
        feature_sha256=hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest(),**params)

class Observer:
    def __init__(self,base):
        with np.load(ASSETS) as f:self.data=dict(f)
        if not np.allclose(base,self.data["base"],rtol=0,atol=1e-7):raise ValueError("Transfer calibration does not match base Hamiltonian")
        self.random=random_weights()
    def predict(self,x,kind):
        z=x if kind=="raw" else encoder(x,TIME_FEATURE,None if kind=="trained" else self.random)
        d=self.data;return np.clip((z-d[kind+"_mean"])/d[kind+"_std"]@d[kind+"_coef"]+d[kind+"_bias"],-1,1)
    def estimate(self,x,mode,prior):
        if mode=="Physics grid":cand=np.arange(len(GRID));proposal=None
        else:
            if mode=="Previous + physics":proposal=np.clip(prior,-1,1)
            else:proposal=self.predict(x,{"Neural + physics":"trained","Direct neural":"trained","Direct raw":"raw","Direct random":"random","Random + physics":"random","Raw + physics":"raw"}[mode])
            if mode.startswith("Direct "):return proposal,proposal,0
            lo=np.clip(np.rint((proposal+1)/STEP).astype(int)-1,0,4)
            indices=CUBE+lo;cand=np.ravel_multi_index(indices.T,(7,7,7))
        table=self.data["grid"];err=table[cand]-x;best=cand[np.argmin(np.einsum("ij,ij->i",err,err))]
        # Same continuous local correction in every candidate-scoring arm.
        step=np.linalg.lstsq(self.data["jac"][best],x-table[best],rcond=1e-8)[0]
        return np.clip(GRID[best]+np.clip(step,-STEP,STEP),-1,1),proposal,len(cand)

def path(seed,n):
    rng=np.random.default_rng(np.random.SeedSequence([seed,80113]))
    k=np.arange(n)[:,None];ph=rng.uniform(-np.pi,np.pi,3);am=rng.uniform(.28,.47,3)
    s=am*np.sin(k*np.array([.37,.29,.45])+ph)
    s+=rng.uniform(-.27,.27,3)*(k>=5)+rng.uniform(-.24,.24,3)*(k>=10)
    return np.clip(s,-.90,.90)

def score(rows):
    return dict(rms=float(np.sqrt(np.mean([r["post_rmse"]**2 for r in rows]))),
        estimate_rmse=float(np.sqrt(np.mean([r["estimate_rmse"]**2 for r in rows]))),
        candidates=int(sum(r["candidates"] for r in rows)),cycles=len(rows),
        median_us=float(np.median([r["observer_us"] for r in rows])))

def trajectory(base,seed,shots,observer,emit=lambda *_:None,n=14,audit_bases=None,audit_shots=2000,*,drifts=None,modes=MODES):
    plant=Plant(base);series=path(seed,n) if drifts is None else drifts;goal=plant.wave(np.zeros(3))
    rng=np.random.default_rng(np.random.SeedSequence([seed,62017]))
    arm={m:np.zeros(3) for m in modes};prior={m:np.zeros(3) for m in modes};rows={m:[] for m in modes}
    for i,drift in enumerate(series):
        uniforms=rng.random((3,shots));cache={}
        for mode in modes:
            u=arm[mode];offset=drift+u
            ck=tuple(offset)
            if ck not in cache:cache[ck]=measure(plant.probabilities(offset),uniforms)
            observation=cache[ck]
            t0=perf_counter_ns()
            est,proposal,nc=observer.estimate(observation,mode,prior[mode])
            elapsed=(perf_counter_ns()-t0)/1e3
            command=np.clip(u-GAIN*est,-1,1)
            prior[mode]=est+command-u
            arm[mode]=command
            coeff=base+(est*SCALE)@D
            post=(drift+command)*SCALE@D
            row=dict(cycle=i+1,drift=(drift*SCALE).tolist(),prior_command=(u*SCALE).tolist(),observed=(offset*SCALE).tolist(),
                proposal=None if proposal is None else (proposal*SCALE).tolist(),estimate=(est*SCALE).tolist(),command=(command*SCALE).tolist(),
                corrected=((drift+command)*SCALE).tolist(),post_rmse=float(np.sqrt(np.mean(post**2))),
                estimate_rmse=float(np.sqrt(np.mean((((est-offset)*SCALE)@D)**2))),candidates=nc,observer_us=elapsed)
            if mode=="Direct neural":
                before=plant.wave(offset);after=plant.wave(drift+command)
                latent=encoder(observation,TIME_FEATURE).astype(float)
                w=observer.data
                standardized=(latent-w["trained_mean"])/w["trained_std"]
                contribution=standardized[:,None]*w["trained_coef"]*SCALE
                row.update(latent=latent.tolist(),attribution=contribution.tolist(),
                    intercept=(w["trained_bias"]*SCALE).tolist(),before_overlap=float(abs(np.vdot(goal,before))**2),after_overlap=float(abs(np.vdot(goal,after))**2),
                    z_before=(abs(before)**2@SPIN).tolist(),z_after=(abs(after)**2@SPIN).tolist(),z_goal=(abs(goal)**2@SPIN).tolist(),estimated_H=coeff.tolist(),implemented_H=(base+post).tolist(),true_H=(base+(offset*SCALE)@D).tolist(),
                    inferred_post_H=(coeff+((command-u)*SCALE)@D).tolist(),features=observation.tolist())
            rows[mode].append(row)
        if audit_bases is not None:
            main=rows["Direct neural"][-1]
            audit_rng=np.random.default_rng(np.random.SeedSequence([seed,443902,i]))
            verified,detail=remeasure(np.array(main["implemented_H"]),audit_bases,audit_shots,audit_rng)
            main.update(audit_H=verified.tolist(),audit_rank=detail["rank"],audit_rmse=detail["coefficient_rmse"],
                        audit_shots=audit_shots, audit_total_shots=2*4*len(audit_bases)*audit_shots)
        emit("neural_cycle",rows["Direct neural"][-1])
    open_rms=float(np.sqrt(np.mean(((series*SCALE)@D)**2)))
    return dict(rows=rows,scores={m:score(r) for m,r in rows.items()},open_rms=open_rms,shots_per_basis=shots,seed=seed)

def benchmark(base,seeds=range(701,713)):
    observer=Observer(base);per=[]
    for seed in seeds:
        r=trajectory(base,seed,1000,observer)
        per.append(dict(seed=seed,open_rms=r['open_rms'],scores=r['scores']))
    agg={}
    for mode in MODES:
        agg[mode]={k:float(np.sqrt(np.mean([p['scores'][mode][k]**2 for p in per]))) for k in ('rms','estimate_rmse')}
        agg[mode]['candidates']=per[0]['scores'][mode]['candidates']//14
    # Identical independent inputs for all ablations, before any control is applied.
    rng=np.random.default_rng(78321);plant=Plant(base);errors={k:[] for k in ('trained','raw','random')}
    for u in rng.uniform(-.95,.95,(96,3)):
        x=measure(plant.probabilities(u),rng.random((3,1000)))
        for k in errors:errors[k].append(((observer.predict(x,k)-u)*SCALE)@D)
    return dict(seeds=per,aggregate=agg,open_rms=float(np.sqrt(np.mean([p['open_rms']**2 for p in per]))),
        head_test={k:float(np.sqrt(np.mean(np.square(e)))) for k,e in errors.items()},test_systems=96)

if __name__=="__main__":
    build_assets();result=benchmark(load_source());(ROOT/'neural'/'benchmark.json').write_text(json.dumps(result,indent=2))
    print('head test',result['head_test'],'controllers',result['aggregate'],flush=True)
