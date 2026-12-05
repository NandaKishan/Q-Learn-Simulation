from pathlib import Path
from datetime import datetime,timezone
import hashlib,json
import numpy as np
from . import physics as ph
from .networks import native_results
from .neural_control import Observer,trajectory
from .challenge import drift_challenge,paired_evidence
from .identify import archived,remeasure
from .tracking import track
from .pulses import PulseProblem,apply_pulses

DEFAULT=dict(prep="neel",duration_ms=4,shots=1000,verify_shots=2000,seed=42,design="uniform",grape=True)

def settings(user):
    if not isinstance(user,dict) or set(user)-set(DEFAULT)-{"custom"}:raise ValueError("Unexpected configuration")
    s={**DEFAULT,**user}
    if s["prep"] not in ph.STATES or s["design"] not in ("uniform","gradient","custom"):raise ValueError("Invalid preset")
    for k,lo,hi in [("shots",16,10000),("verify_shots",200,20000),("seed",0,2**32-1)]:
        if type(s[k]) is not int or not lo<=s[k]<=hi:raise ValueError(f"{k} must be an integer in [{lo},{hi}]")
    if s["duration_ms"] not in (1.5,4,8) or type(s["grape"]) is not bool:raise ValueError("Invalid duration or pulse setting")
    if s["design"]=="custom":
        t=ph.user_target(s.get("custom"))
        if np.max(abs(t))>2000:raise ValueError("Interactive target limit is 2,000 rad/s per term")
    return s

def dump(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
def compact(x):return np.asarray(x).round(8).tolist()
def run(config,out,emit=lambda *_:None):
    cfg=settings(config);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    children=np.random.SeedSequence(cfg["seed"]).spawn(5)
    emit("stage",dict(text="Decoding archived ten-ion measurements"))
    emit("stage",dict(text="Executing both archived neural checkpoints on their experimental inputs"))
    native=native_results()
    emit("native",dict(rmse=native["forecast"]["rmse"],examples=native["forecast"]["examples"]))
    archive=ph.load_source();c,bases,history=archived(emit)
    diff=float(np.max(abs(c-archive)))
    if diff>1e-7:raise ArithmeticError("Live reconstruction disagrees with Phase 2")
    emit("stage",dict(text="Estimating the current Hamiltonian and applying a correction each cycle"))
    observer=Observer(c)
    neural=trajectory(c,cfg["seed"],cfg["shots"],observer,emit,audit_bases=bases,audit_shots=cfg["verify_shots"])
    neural["benchmark"]=json.loads((ph.ROOT/"neural"/"benchmark.json").read_text())
    neural["paired_evidence"]=paired_evidence(neural["benchmark"])
    challenge=drift_challenge(c,cfg["seed"],cfg["shots"],observer,emit)
    dump(out/"drift_challenge.json",challenge)
    dump(out/"neural_feedback.json",neural)
    dump(out/"checkpoint_inference.json",native)
    t=ph.user_target(cfg["custom"]) if cfg["design"]=="custom" else ph.target(c,cfg["design"])
    emit("stage",dict(text="Optimising seven bounded virtual controls"))
    after,opt=ph.retune(c,t,emit)
    for name,coef,role in [("source",c,"experimental-data fit"),("target",t,"chosen design target"),("optimised",after,"virtual retuning")]:
        dump(out/(name+"_hamiltonian.json"),ph.record(coef,role))
    dump(out/"optimisation_metrics.json",opt)
    dump(out/"identification_history.json",history)
    times=np.linspace(0,cfg["duration_ms"],81)
    tracks={};states={};stats={};shotdata={}
    for n,(key,coef) in enumerate([("original",c),("optimised",after),("target",t)]):
        emit("stage",dict(text=f"Evolving {key} chain and sampling readout"))
        v=ph.waves(coef,cfg["prep"],times[-1]*.001,len(times));states[key]=v
        o=ph.observations(v);d=ph.sample(o["p"],cfg["shots"],np.random.default_rng(children[n]))
        stats[key]=dict(max_norm_error=o["norm_error"],shot_z_rmse=float(np.sqrt(np.mean((d["z_sample"]-o["z"])**2))))
        np.savez_compressed(out/(key+"_dynamics.npz"),time_ms=times,amplitudes=v,**o)
        for field in ("counts","z_sample","zz_sample"):shotdata[key+"_"+field]=d[field]
        top=np.argsort(-o["p"],axis=1)[:,:6]
        tracks[key]={k:compact(o[k]) for k in ("x","y","z","zz","entropy")}
        tracks[key].update(shotZ=compact(d["z_sample"]),shotZZ=compact(d["zz_sample"]),basis=top.tolist(),
            probability=compact(np.take_along_axis(o["p"],top,axis=1)),frequencies=np.take_along_axis(d["counts"],top,axis=1).tolist())
    np.savez_compressed(out/"simulated_shots.npz",time_ms=times,bitstrings=np.array([f"{k:010b}" for k in ph.BITS]),**shotdata)
    for key in ("original","optimised"):
        tracks[key]["overlap"]=compact(abs(np.einsum("ti,ti->t",states["target"].conj(),states[key]))**2)
        stats[key]["z_target_rmse"]=float(np.sqrt(np.mean((np.array(tracks[key]["z"])-tracks["target"]["z"])**2)))
        stats[key]["zz_target_rmse"]=float(np.sqrt(np.mean((np.array(tracks[key]["zz"])-tracks["target"]["zz"])**2)))
        stats[key]["endpoint_overlap"]=tracks[key]["overlap"][-1]
        stats[key]["endpoint_tv"]=float(np.sum(abs(abs(states[key][-1])**2-abs(states["target"][-1])**2))/2)
    verify={}
    for i,(key,coef) in enumerate([("original",c),("optimised",after)]):
        emit("stage",dict(text=f"Re-identifying {key} chain from fresh simulated shots"))
        estimate,metric=remeasure(coef,bases,cfg["verify_shots"],np.random.default_rng(children[3+i]))
        metric["target_loss"]=ph.loss(estimate,t);verify[key]=metric
    dump(out/"remeasurement.json",verify)
    emit("stage",dict(text="Tracking hidden virtual field drift from finite-shot probes"))
    tracking=track(after,cfg["seed"],emit)
    dump(out/"drift_tracking.json",tracking)
    pulse=None
    if cfg["grape"]:
        emit("stage",dict(text="Designing piecewise Z pulses with GRAPE"))
        problem=PulseProblem(after,t,cfg["prep"],cfg["duration_ms"])
        pulse=problem.solve(emit,maxiter=60)
        pv=apply_pulses(after,cfg["prep"],pulse)
        independent=float(abs(np.vdot(states["target"][-1],pv[-1]))**2)
        if abs(independent-pulse["final"])>1e-8:raise ArithmeticError("Pulse propagation mismatch")
        pulse["verified_final"]=independent
        po=ph.observations(pv)
        pulse["z"]=compact(po["z"])
        np.savez_compressed(out/"pulse_dynamics.npz",time_ms=np.linspace(0,times[-1],len(pv)),amplitudes=pv,z=po["z"])
        dump(out/"grape.json",pulse)
    hashes={p:hashlib.sha256((ph.INPUT/p).read_bytes()).hexdigest() for p in ("hamiltonian_10.npz","state1_2.zip")}
    summary=dict(created_utc=datetime.now(timezone.utc).isoformat(),config=cfg,phase2_max_difference=diff,
                 input_sha256=hashes,initial_state_norm=float(np.linalg.norm(ph.state(cfg["prep"]))),
                 matrix_shape=[1024,1024],terms=100,units="rad/s",stats=stats,weights="one third per family",
                 verification_loss={k:v["target_loss"] for k,v in verify.items()},optimisation=opt,
                 drift_rmse=[tracking["field_rmse_uncontrolled"],tracking["post_update_rmse"]],pulse_endpoint=pulse["final"] if pulse else None)
    dump(out/"phase3_summary.json",summary)
    view=dict(challenge=challenge,neural=neural,native=native,summary=summary,labels=ph.LABELS,times=times.tolist(),pairs=[[i+1,j+1] for i,j in ph.PAIRS],tracks=tracks,
              history=history,source=c.tolist(),retuned=after.tolist(),target=t.tolist(),verification=verify,pulse=pulse,tracking=tracking)
    (out/"dashboard.json").write_text(json.dumps(view,separators=(",",":"),allow_nan=False))
    emit("stage",dict(text="Rendering comparison plots"));plots(out,view)
    return view

def plots(out,v):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    times=v["times"];colors=["#855cac","#00816f","#c36c27"]
    def finish(fig,name):
        fig.tight_layout();fig.savefig(out/name,dpi=150,bbox_inches="tight");plt.close(fig)
    for field,pair,name in [("z",0,"magnetisation_comparison.png"),("zz",0,"correlation_comparison.png")]:
        fig,ax=plt.subplots(figsize=(7,3.5))
        for key,color in zip(("original","optimised","target"),colors):ax.plot(times,np.array(v["tracks"][key][field])[:,pair],label=key,color=color)
        ax.set(xlabel="Evolution time (ms)",ylabel="⟨Z₁⟩" if field=="z" else "⟨Z₁Z₂⟩");ax.legend();finish(fig,name)
    fig,axs=plt.subplots(2,3,figsize=(10,6),constrained_layout=True)
    scale=max(np.max(np.abs(v[k][10:])) for k in ("source","retuned","target"))
    for col,k in enumerate(("source","retuned","target")):
        for row,family in enumerate(("XX","YY")):
            arr=np.full((10,10),np.nan)
            for index,(i,j) in enumerate(ph.PAIRS):arr[i,j]=arr[j,i]=v[k][10+45*row+index]
            im=axs[row,col].imshow(arr,vmin=-scale,vmax=scale,cmap="PuOr_r")
            axs[row,col].set(title=f"{k} · {family}",xlabel="Ion",ylabel="Ion",xticks=[0,4,9],xticklabels=[1,5,10],yticks=[0,4,9],yticklabels=[1,5,10])
    fig.colorbar(im,ax=axs.ravel().tolist(),label="Coupling (rad/s)",shrink=.75)
    fig.savefig(out/"coefficient_heatmaps.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,3.5));ax.plot(v["summary"]["optimisation"]["history"],marker=".")
    ax.set(xlabel="Accepted optimisation iterate",ylabel="Weighted mismatch (rad/s)²");finish(fig,"optimisation_convergence.png")
