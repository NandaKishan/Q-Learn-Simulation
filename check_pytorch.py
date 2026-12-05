"""Optional parity check on a machine with CPU PyTorch installed."""
import importlib.util
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
import torch
from lab.physics import ROOT
from lab.networks import reconstruct,forecast
torch.set_num_threads(1)

def trained(script,model,checkpoint,nested=False):
    spec=importlib.util.spec_from_file_location(script,ROOT/"upstream"/"backend"/(script+".py"))
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    m=getattr(mod,model)();w=torch.load(ROOT/"upstream"/"models"/(checkpoint+".pt"),map_location="cpu",weights_only=True)
    m.load_state_dict(w["model"] if nested else w);return m.eval()

if __name__=="__main__":
    a=trained("train_model","MaskedDynamicsNet","best_masked_dynamics")
    b=trained("train_hamiltonian","DynamicsNet","hamiltonian_nn_best",True)
    rng=np.random.default_rng(234)
    with torch.inference_mode():
        x=rng.random((7,3,64),dtype=np.float32);p=rng.random((7,51),dtype=np.float32);t=rng.random((7,1),dtype=np.float32)
        for expected,actual in ((a(torch.from_numpy(x)),reconstruct(x)),(b(torch.from_numpy(p),torch.from_numpy(t)),forecast(p,t))):
            for u,v in zip(expected,actual):
                err=np.max(np.abs(u.numpy()-v));print("max absolute difference",err)
                np.testing.assert_allclose(u.numpy(),v,rtol=1e-4,atol=3e-5)
    print("Both original PyTorch architectures match the portable forward pass.")
