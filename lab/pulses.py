"""Bounded, piecewise-constant GRAPE, with exact slice Frechet derivative actions."""
import numpy as np
from scipy.sparse import bmat,diags
from scipy.sparse.linalg import expm_multiply
from scipy.optimize import minimize
from .physics import SPIN,DIM,hamiltonian,state

class PulseProblem:
    def __init__(self,base,target,prep,milliseconds,slices=6):
        self.n=slices;self.dt=milliseconds*1e-3/slices
        self.h=hamiltonian(base)
        self.initial=state(prep)
        self.goal=expm_multiply(-1j*self.dt*slices*hamiltonian(target),self.initial,traceA=0)
        # Fixed spatial field profiles. Each amplitude is bounded by 250 rad/s.
        self.controls=[diags(SPIN@p,format="csr")*250 for p in
            (np.linspace(-1,1,10),(-1.)**np.arange(10))]
    def evaluate(self,x):
        blocks=[];derivatives=[];psi=self.initial
        for u in x.reshape(self.n,2):
            a=(-1j*self.dt)*(self.h+u[0]*self.controls[0]+u[1]*self.controls[1])
            b,d=[(-1j*self.dt)*g for g in self.controls]
            aug=bmat([[a,None,None],[b,a,None],[d,None,a]],format="csr")
            values=expm_multiply(aug,np.r_[psi,np.zeros(2*DIM,complex)],traceA=0.).reshape(3,DIM)
            psi=values[0];derivatives.append(values[1:]);blocks.append(a)
        overlap=np.vdot(self.goal,psi)
        adj=self.goal;grad=np.empty((self.n,2))
        for k in reversed(range(self.n)):
            grad[k]=-2*np.real(overlap.conjugate()*(derivatives[k]@adj.conj()))
            if k:adj=expm_multiply(-blocks[k],adj,traceA=0.)
        return float(1-abs(overlap)**2),grad.ravel()
    def solve(self,emit,maxiter=15):
        history=[]
        cached={}
        def fun(x):
            f,g=self.evaluate(x);cached.update(x=x.copy(),f=f);return f,g
        def log(x):
            f=cached["f"] if np.array_equal(cached.get("x"),x) else fun(x)[0]
            history.append(1-f);emit("pulse",dict(iteration=len(history)-1,overlap=1-f))
        x=np.zeros(self.n*2);fun(x);log(x)
        fit=minimize(fun,x,jac=True,bounds=[(-1,1)]*len(x),method="L-BFGS-B",callback=log,
                     options=dict(maxiter=maxiter,ftol=1e-10,gtol=1e-7))
        return dict(initial=history[0],final=float(1-fit.fun),history=history,
                    pulses=(fit.x.reshape(-1,2)*250).tolist(),slice_ms=self.dt*1000,
                    bounds_rad_s=250,channels=["Z gradient","Staggered Z"],iterations=fit.nit,
                    converged=bool(fit.success),message=str(fit.message))

def apply_pulses(base,prep,pulse):
    """Independent propagation of accepted physical amplitudes for endpoint verification."""
    h=hamiltonian(base);v=state(prep);seq=[v]
    for gradient,staggered in pulse["pulses"]:
        fields=gradient*np.linspace(-1,1,10)+staggered*(-1.)**np.arange(10)
        v=expm_multiply(-1j*pulse["slice_ms"]*.001*(h+diags(SPIN@fields)),v,traceA=0)
        seq.append(v)
    return np.array(seq)
