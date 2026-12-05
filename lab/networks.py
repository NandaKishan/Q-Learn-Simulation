"""CPU forward passes for the two archived networks; parameter names match train scripts."""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from scipy.special import erf,expit
from .physics import ROOT

@lru_cache(maxsize=2)
def weights(name):
    from neural.export_weights import read_weights
    hashes=json.loads((ROOT/"neural"/"checkpoints.json").read_text())
    return read_weights(name,hashes[name])

def gelu(x):return .5*x*(1+erf(x/np.float32(np.sqrt(2))))
def dense(x,w,key):return x@w[key+".weight"].T+w[key+".bias"]
def encoder(x,t,w=None):
    if w is None:w=weights("hamiltonian_nn_best")
    x=np.asarray(x,dtype=np.float32)
    time=np.broadcast_to(np.asarray(t,dtype=np.float32),x.shape[:-1]+(1,))
    h=gelu(dense(np.concatenate([x,time],axis=-1),w,"encoder.0"))
    h=(h-h.mean(-1,keepdims=True))/np.sqrt(h.var(-1,keepdims=True)+1e-5)
    h=h*w["encoder.2.weight"]+w["encoder.2.bias"]
    return dense(gelu(dense(h,w,"encoder.3")),w,"encoder.5")

def forecast(x,t):
    w=weights("hamiltonian_nn_best");z=encoder(x,t,w)
    time=np.broadcast_to(np.asarray(t,dtype=np.float32),z.shape[:-1]+(1,))
    h=gelu(dense(np.concatenate([z,time],axis=-1),w,"decoder.0"))
    return dense(gelu(dense(h,w,"decoder.2")),w,"decoder.4"),z

def conv(h,w,key,padding,stride=1):
    kernel=w[key+".weight"]
    padded=np.pad(h,((0,0),(0,0),(padding,padding)))
    frames=np.lib.stride_tricks.sliding_window_view(padded,kernel.shape[-1],axis=-1)[:,:,::stride,:]
    flat=frames.transpose(0,2,1,3).reshape(h.shape[0],frames.shape[2],-1)
    return (flat@kernel.reshape(kernel.shape[0],-1).T+w[key+".bias"]).transpose(0,2,1)

def transpose_conv(h,w,key):
    kernel=w[key+".weight"];batch,_,length=h.shape
    out=np.zeros((batch,kernel.shape[1],(length-1)*2+kernel.shape[2]),dtype=np.float32)
    for k in range(kernel.shape[2]):
        out[:,:,k:k+2*length:2]+=np.einsum("bcl,co->bol",h,kernel[:,:,k],optimize=True)
    return out[:,:,1:-1]+w[key+".bias"][None,:,None]

def reconstruct(h):
    w=weights("best_masked_dynamics");h=np.asarray(h,dtype=np.float32)
    for key,pad,stride in [("0",3,1),("2",2,2),("4",2,2),("6",2,2)]:
        h=gelu(conv(h,w,"encoder."+key,pad,stride))
    z=dense(h.mean(-1),w,"to_latent")
    h=dense(z,w,"from_latent").reshape(-1,160,8)
    for key in ("0","2","4"):h=gelu(transpose_conv(h,w,"decoder."+key))
    return expit(conv(h,w,"decoder.6",2)[:,0]),z

def make_examples():
    source=ROOT/"upstream"/"results"
    with np.load(source/"hamiltonian_51_raw.npz") as z:
        s=np.asarray(z["settings"]);t=np.asarray(z["times_us"]);c=z["codes"]
        ids,si=np.unique(s,return_inverse=True);times,ti=np.unique(t,return_inverse=True)
        group=si*len(times)+ti;counts=np.bincount(group)
        marg=np.stack([np.bincount(group,weights=((c>>j)&1),minlength=len(counts))/counts for j in range(51)],axis=-1).reshape(len(ids),len(times),51)
    order=np.arange(len(ids));np.random.default_rng(42).shuffle(order)
    traces=json.loads((source/"experimental_traces.json").read_text())
    metrics=json.loads((source/"training_metrics.json").read_text())
    preview=np.array(metrics['preview']['target'])
    picks=[];matches=[]
    for n,tr in enumerate(traces):
        x=np.array(tr['x'],np.float32);y=np.array(tr['y'],np.float32)
        for start in (range(0,len(y)-63,8) if len(y)>=64 else [0]):
            yy=y[start:start+64];xx=x[start:start+64]
            if len(yy)<2:continue
            step=np.linspace(0,1,len(yy),dtype=np.float32);dst=np.linspace(0,1,64,dtype=np.float32)
            xn=(xx-xx.min())/(xx.max()-xx.min()) if xx.max()>xx.min() else step
            yy=np.interp(dst,step,yy).astype('f4');xn=np.interp(dst,step,xn).astype('f4')
            rec=(tr['experiment_id'],tr['type'],start,xn,yy)
            if np.allclose(yy,preview,atol=1e-7,rtol=0):matches.append(rec)
            if start==0 and sum(a[1]==tr['type'] for a in picks)<6:picks.append(rec)
    if len(matches)==1:picks=[matches[0]]+[r for r in picks if (r[0],r[2])!=(matches[0][0],matches[0][2])]
    np.savez_compressed(ROOT/"neural"/"examples.npz",marg=marg.astype('f4'),ids=ids,order=order,times=times,
               curve=np.stack([r[4] for r in picks]),coord=np.stack([r[3] for r in picks]),kind=[r[1] for r in picks],
               names=[r[0] for r in picks],starts=[r[2] for r in picks],has_preview=len(matches)==1)
    print("Matched archived test preview:",len(matches))

def native_results():
    root=ROOT/"upstream"/"results"
    m1=json.loads((root/"training_metrics.json").read_text());m2=json.loads((root/"hamiltonian_training.json").read_text())
    with np.load(ROOT/"neural"/"examples.npz") as db:
        allm=db["marg"];mon=db['order'][160:];sel=allm[mon];times=db['times']
        t=(times[:-1]+1)/max(times)
        predictions,z=forecast(sel[:,:-1],t[None,:,None])
        rmse=lambda err:float(np.sqrt(np.mean(err.astype(float)**2)))
        global_rmse=rmse(predictions-sel[:,1:])
        if abs(global_rmse-m2['best_test_rmse'])>2e-5:raise ValueError("51-ion checkpoint disagrees with archived score")
        pred=dict(ids=db['ids'][mon].tolist(),times=times.tolist(),truth=sel.round(6).tolist(),pred=predictions.round(6).tolist(),
                  rmse=global_rmse,persistence=rmse(sel[:,:-1]-sel[:,1:]),time_mean=rmse(sel[:,1:]-allm[db['order'][:160],1:].mean(0)),
                  history=[r['test_rmse'] for r in m2['history']],epochs=len(m2['history']),
                  best_epoch=1+int(np.argmin([r['test_rmse'] for r in m2['history']])),examples=400,
                  latent_norm=np.linalg.norm(z,axis=2).round(4).tolist())
        y=db['curve'];x=db['coord'];k=db['kind'];inp=y.copy();inp[:,21:42]=.5
        p,latent=reconstruct(np.stack([inp,x,np.repeat((k=='ramsey')[:,None],64,axis=1)],axis=1))
        interp=np.stack([np.interp(np.arange(21,42),[20,42],[row[20],row[42]]) for row in y])
        curves=[]
        for i,a in enumerate(p):
            curves.append(dict(name=str(db['names'][i]),start=int(db['starts'][i]),kind=str(k[i]),actual=y[i].tolist(),pred=a.tolist(),
                preview=bool(i==0 and db['has_preview']),rmse=rmse(a[21:42]-y[i,21:42]),interpolation=rmse(interp[i]-y[i,21:42]),
                latent_norm=float(np.linalg.norm(latent[i]))))
    cnn=dict(curves=curves,epoch=m1['current_epoch'],best_epoch=int(np.argmin(m1['val_loss'])+1),
             train=m1['train_loss'],val=m1['val_loss'],mask=[21,42])
    return dict(cnn=cnn,forecast=pred,checkpoints=json.loads((ROOT/'neural/checkpoints.json').read_text()))

def single_inference(req):
    """On-demand inference for a chosen original example. Payloads use finite bounded indices."""
    def idx(key,upper):
        n=req.get(key)
        if type(n) is not int or not 0<=n<upper:raise ValueError(f"Invalid {key}")
        return n
    with np.load(ROOT/"neural"/"examples.npz") as db:
        if req.get("task")=="forecast":
            test=db['order'][160:];s=test[idx("setting",len(test))];a=idx("time",10)
            marg=db["marg"][s];times=db["times"]
            pred,z=forecast(marg[a],(times[a]+1)/times[-1])
            return dict(pred=pred.tolist(),actual=marg[a+1].tolist(),prior=marg[a].tolist(),
                        latent=z.tolist(),time_us=int(times[a+1]),setting=int(db['ids'][s]))
        if req.get("task")=="mask":
            i=idx("curve",len(db["names"]));start=idx("start",43)
            y=db["curve"][i];x=db["coord"][i];masked=y.copy();masked[start:start+21]=.5
            inp=np.stack([masked,x,np.full(64,db["kind"][i]=="ramsey")]).astype('f4')
            p,z=reconstruct(inp[None])
            return dict(pred=p[0].tolist(),actual=y.tolist(),input=masked.tolist(),start=start,
                        mask_rmse=float(np.sqrt(np.mean((y[start:start+21]-p[0,start:start+21])**2))),latent=z[0].tolist())
    raise ValueError("Unknown inference task")
