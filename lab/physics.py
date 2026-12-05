"""Spin-1/2 chain; ion 1 is bit 0 and coefficients are rad s^-1."""
from pathlib import Path
from itertools import combinations
import json
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import expm_multiply
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "inputs"
N, DIM = 10, 1024
BITS = np.arange(DIM)
SPIN = 1 - 2 * ((BITS[:,None] >> np.arange(N)) & 1)
PAIRS = list(combinations(range(N), 2))
ZZ = np.column_stack([SPIN[:,i]*SPIN[:,j] for i,j in PAIRS])
LABELS = [f"B[{i+1}]" for i in range(N)] + [
    f"J{a}[{i+1},{j+1}]" for a in ("xx","yy") for i,j in PAIRS]
STATES = ("neel","zeros","ones","plus","state1","state2","local")
NAMES = ["Uniform Z shift","Z gradient","Z curvature","XX gain","YY gain","XX nearest gain","YY nearest gain"]
UNITS = ["rad/s","rad/s","rad/s","fraction","fraction","fraction","fraction"]
LIMIT = np.array([180,160,160,.55,.55,.3,.3])
W = np.repeat([1/30,1/135,1/135],[10,45,45])  # equal family influence

def validate(c):
    c=np.asarray(c,dtype=float)
    if c.shape!=(100,) or not np.isfinite(c).all():
        raise ValueError("Expected exactly 100 finite real coefficients")
    return c

def load_source():
    with np.load(INPUT/"hamiltonian_10.npz",allow_pickle=False) as a:
        if a["labels"].tolist()!=LABELS: raise ValueError("Phase 2 term ordering changed")
        return validate(a["coefficients"]).copy()

def record(c,role):
    return dict(role=role,unit="rad/s",ion_1_bit=0,labels=LABELS,coefficients=validate(c).tolist())

def user_target(obj):
    if not isinstance(obj,dict) or obj.get("labels")!=LABELS or obj.get("unit")!="rad/s" or obj.get("ion_1_bit")!=0:
        raise ValueError("Target requires the exported labels, rad/s and ion_1_bit=0")
    return validate(obj.get("coefficients"))

def hamiltonian(c):
    c=validate(c)
    # XX flips two bits with +1. YY flips them with -z_i*z_j.
    rows=[BITS]; cols=[BITS]; values=[SPIN@c[:10]]
    for k,(i,j) in enumerate(PAIRS):
        rows.append(BITS^(1<<i)^(1<<j));cols.append(BITS)
        values.append(c[10+k]-c[55+k]*ZZ[:,k])
    h=csr_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(DIM,DIM))
    h.eliminate_zeros()
    if (h-h.T).nnz: raise ArithmeticError("Hamiltonian is not Hermitian")
    return h

def state(name):
    if name not in STATES: raise ValueError("Unknown initial preparation")
    if name in ("zeros","ones","neel","local"):
        k={"zeros":0,"ones":1023,"neel":int("1010101010",2),"local":1}[name]
        v=np.zeros(DIM,complex);v[k]=1;return v
    theta,phi={"plus":(np.pi/2,0),"state2":(np.pi/2,np.pi/2),"state1":(.67*np.pi,0)}[name]
    one=np.array([np.cos(theta/2),np.exp(1j*phi)*np.sin(theta/2)])
    v=np.array([1.])
    for _ in range(N):v=np.kron(v,one)
    return v

def waves(c,name,tmax,points):
    return expm_multiply(-1j*hamiltonian(c),state(name),start=0,stop=tmax,num=points,traceA=0.)

def observations(v):
    p=abs(v)**2
    norm=float(np.max(abs(p.sum(axis=1)-1)))
    if norm>1e-9:raise ArithmeticError("State norm failed")
    x=[];y=[]
    for i in range(N):
        low=BITS[(BITS&(1<<i))==0]; a=v[:,low]; b=v[:,low|(1<<i)]
        overlap=(a.conj()*b).sum(axis=1);x.append(2*overlap.real);y.append(2*overlap.imag)
    # Pure-state half-chain entanglement entropy in bits, ions 1–5 vs 6–10.
    s2=np.linalg.svd(v.reshape(-1,32,32),compute_uv=False)**2
    entropy=-np.sum(s2*np.log2(np.maximum(s2,1e-300)),axis=1)
    return dict(p=p,z=p@SPIN,zz=p@ZZ,x=np.array(x).T,y=np.array(y).T,entropy=entropy,norm_error=norm)

def target(c,kind):
    t=c.copy()
    if kind=="uniform":
        t[:10]=100
        for d in range(1,10):
            idx=np.array([k for k,(i,j) in enumerate(PAIRS) if j-i==d])
            avg=np.mean(np.r_[c[10+idx],c[55+idx]])
            t[10+idx]=avg;t[55+idx]=avg
    elif kind=="gradient":
        t[:10]=c[:10]+75-95*np.linspace(-1,1,10)
        t[10:55]*=.82;t[55:]*=1.18
    else:raise ValueError("Unknown design target")
    return t

def actuators(c):
    a=np.zeros((100,7));x=np.linspace(-1,1,N)
    a[:10,0]=1;a[:10,1]=x;a[:10,2]=x*x-np.mean(x*x)
    a[10:55,3]=c[10:55];a[55:,4]=c[55:]
    nn=[k for k,(i,j) in enumerate(PAIRS) if j==i+1]
    a[10+np.array(nn),5]=c[10+np.array(nn)];a[55+np.array(nn),6]=c[55+np.array(nn)]
    return a

def loss(c,t):return float(W@((c-t)**2))

def retune(c,t,emit=lambda *_:None):
    a=actuators(c)*LIMIT
    def objective(u):
        err=c+a@u-t
        return float(W@(err*err)),2*a.T@(W*err)
    history=[]
    def log(u):
        value=objective(u)[0];history.append(value);emit("optimise",dict(iteration=len(history)-1,loss=value))
    log(np.zeros(7))
    fit=minimize(objective,np.zeros(7),jac=True,method="L-BFGS-B",bounds=[(-1,1)]*7,
                 callback=log,options={"ftol":1e-14,"gtol":1e-9,"maxiter":250})
    u=fit.x;out=c+a@u;end=loss(out,t)
    if end>history[0]+1e-8 or np.any(abs(u)>1+1e-12):raise ArithmeticError("Invalid optimiser result")
    return out,dict(initial=history[0],final=end,reduction_pct=100*(1-end/history[0]) if history[0]>0 else None,
        history=history,controls=(u*LIMIT).tolist(),names=NAMES,units=UNITS,bounds=LIMIT.tolist(),
        converged=bool(fit.success),message=str(fit.message),iterations=int(fit.nit))

def sample(p,shots,rng):
    counts=np.array([rng.multinomial(shots,row/row.sum()) for row in p])
    return dict(counts=counts,z_sample=counts@SPIN/shots,zz_sample=counts@ZZ/shots,
                p_sample=counts/shots)
