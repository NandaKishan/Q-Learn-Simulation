"""Causal one-parameter tracking on the full, interacting, 10-ion virtual plant."""
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import expm_multiply
from .physics import SPIN,hamiltonian,state
from .identify import rotate_measurement

def track(base,seed,emit,shots=512,cycles=14):
    h=hamiltonian(base); field=diags(SPIN.sum(axis=1),format="csr",dtype=float)
    probe=state("plus");tau=.00085
    axes=[np.ones(10,int),np.full(10,2)]
    def readout(delta):
        v=expm_multiply(-1j*tau*(h+delta*field),probe,traceA=0)
        dist=np.array([rotate_measurement(v,a) for a in axes])
        return dist/dist.sum(axis=1,keepdims=True)
    grid=np.arange(-200.,201.,5.)
    log_table=np.log(np.maximum(np.stack([readout(d) for d in grid]),1e-14)).reshape(len(grid),-1)
    rng=np.random.default_rng(np.random.SeedSequence([seed,701]))
    phase=rng.uniform(-.3,.3); drift=55*np.sin(np.arange(cycles)*.38+phase)+55*(np.arange(cycles)>=5)-20
    u=0.;rows=[];gain=.82
    for k,delta in enumerate(drift):
        actual=delta+u
        counts=np.array([rng.multinomial(shots,p) for p in readout(actual)])
        # This estimator takes only a histogram, not the injected offset.
        likelihood=log_table@counts.ravel();j=int(likelihood.argmax())
        estimate=grid[j]
        if 0<j<len(grid)-1:
            a,b,c=likelihood[j-1:j+2]
            if a-2*b+c<0:estimate+=5*np.clip(.5*(a-c)/(a-2*b+c),-.5,.5)
        command=float(np.clip(u-gain*estimate,-125,125))
        row=dict(cycle=k+1,drift=float(delta),prior_command=u,prior_residual=float(actual),
                 estimate=float(estimate),command=command,residual=float(delta+command))
        rows.append(row);emit("track",row);u=command
    rms=lambda k:float(np.sqrt(np.mean([r[k]**2 for r in rows])))
    return dict(rows=rows,field_rmse_uncontrolled=rms("drift"),post_update_rmse=rms("residual"),
                pre_update_rmse=rms("prior_residual"),estimation_rmse=float(np.sqrt(np.mean([(r["prior_residual"]-r["estimate"])**2 for r in rows]))),
                shots_per_basis=shots,tau_us=tau*1e6,gain=gain,command_limit=125,grid_rad_s=grid.tolist())
