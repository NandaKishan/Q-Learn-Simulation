"""Locked retrospective single-split evaluation. Compare predictions in the same Pauli basis."""
import argparse
import csv
import io
import json
import sys
import zipfile
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import expm_multiply
p=argparse.ArgumentParser()
p.add_argument("--repo",required=True,type=Path)
p.add_argument("--out",required=True,type=Path)
args=p.parse_args()
sys.path.insert(0,str(args.repo.resolve()/"inputs"))
import learn_hamiltonian_10 as q

def load_all(z,folder):
    rows=[]
    for r in range(1,201):
        mat=loadmat(io.BytesIO(z.read(f"{folder}/DataHLRU{r}.mat")),squeeze_me=True)
        cells=mat["dataT"].ravel()[:4]
        assert all(np.array_equal(a[:,0],np.arange(21)*500) for a in cells)
        rows.append(np.column_stack([a[:,1:] for a in cells]).astype(np.uint64))
    return np.stack(rows)

def make_operator(term):
    col=np.arange(2**10)
    row=col.copy()
    amp=np.ones(len(col),complex)
    for i,axis in enumerate(term):
        sign=1-2*((col>>i)&1)
        if axis in (1,2):row^=1<<i
        if axis==2:amp*=1j*sign
        if axis==3:amp*=sign
    return coo_matrix((amp,(row,col)),shape=(1024,1024)).tocsr()

def product_vector(v):
    vals,vecs=np.linalg.eigh(np.array([[v[2],v[0]-1j*v[1]],[v[0]+1j*v[1],-v[2]]]))
    one=vecs[:,-1]; state=one
    for _ in range(9):state=np.kron(one,state)
    return state

out=args.out
out.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(args.repo/"inputs/state1_2.zip") as z:
    states=[load_all(z,k) for k in ("state1","state2")]
test=np.sort(np.random.default_rng(2026).choice(200,40,replace=False))
train=np.setdiff1d(np.arange(200),test)
q.N_SETTINGS=len(train)
trdata=[s[train,:4] for s in states]
trbasis=q.infer_bases(*trdata)
traces=[q.build_correlator_traces(s,trbasis) for s in trdata]
terms,labels=q.make_hamiltonian_basis()
obs=q.make_observables()
M,b=q.build_system(traces,terms,obs)
c,_,rank,sv=np.linalg.lstsq(M,b,rcond=1e-10)
assert rank==100
q.N_SETTINGS=len(test)
tb=q.infer_bases(*(s[test,:1] for s in states))
H=sum(float(v)*make_operator(h) for h,v in zip(terms,c))
assert np.max(abs((H-H.getH()).toarray()))<1e-12
records=[]
for state_id,(data,v) in enumerate(zip(states,[q.BLOCH_STATE1,q.BLOCH_STATE2]),1):
    psi=product_vector(v)
    waves=expm_multiply(-1j*H,psi,start=0,stop=.01,num=21,traceA=0)
    for ion in range(10):
        for axis in (1,2,3):
            matches=test[tb[:,ion]==axis]
            assert len(matches)>0
            shots=data[matches]
            observed=(1.-2.*((shots>>ion)&1)).mean(axis=(0,2))
            P=make_operator(obs[3*ion+axis-1])
            pred=np.einsum('ij,ij->i',waves.conj(),(P@waves.T).T).real
            assert abs(pred[0]-v[axis-1])<1e-10
            for t in range(4,21):
                records.append((state_id,ion+1,"XYZ"[axis-1],500*t,len(matches),observed[t],pred[t],observed[3]))
with (out/"holdout.csv").open("w",newline="") as f:
    w=csv.writer(f);w.writerow(["state","ion","axis","time_us","matching_settings","observed","hamiltonian","persistence"]);w.writerows(records)
a=np.array([r[-3:] for r in records])
scores=lambda x:np.sqrt(((x[:,1:]-x[:,:1])**2).mean(axis=0)).tolist()
result=dict(seed=2026,train_RU=(train+1).tolist(),test_RU=(test+1).tolist(),train_shape=M.shape,rank=int(rank),condition=sv[0]/sv[-1],test_cells=len(a),score_order=["hamiltonian","persistence"],rmse=scores(a),state1_rmse=scores(a[:510]),state2_rmse=scores(a[510:]))
(out/"holdout.json").write_text(json.dumps(result,indent=2)+"\n")
np.savez_compressed(out/"holdout_fit.npz",coefficients=c,labels=labels)
print(result["rmse"])
