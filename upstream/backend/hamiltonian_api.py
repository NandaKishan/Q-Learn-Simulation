"""FastAPI router for live Q-LEARN Hamiltonian-stage training."""
from __future__ import annotations
import json, subprocess, sys, os
from pathlib import Path
from fastapi import APIRouter

ROOT=Path(__file__).resolve().parents[1]
RES=ROOT/'results'; TRAIN=ROOT/'backend'/'train_hamiltonian.py'
router=APIRouter(prefix='/api/hamiltonian', tags=['hamiltonian'])

@router.get('/metrics')
def metrics():
    p=RES/'hamiltonian_training.json'
    if not p.exists():
        return {'status':'idle','history':[]}
    try: return json.loads(p.read_text())
    except Exception as e: return {'status':'error','error':str(e),'history':[]}

@router.get('/status')
def status():
    return metrics()

@router.post('/start')
def start(epochs:int=500,batch:int=256):
    # One training process at a time; PID marker avoids accidental duplicates.
    pidfile=RES/'hamiltonian_training.pid'
    if pidfile.exists():
        try:
            pid=int(pidfile.read_text().strip())
            os.kill(pid,0)
            return {'started':False,'pid':pid,'reason':'already_running'}
        except Exception: pidfile.unlink(missing_ok=True)
    cmd=[sys.executable,str(TRAIN),'--epochs',str(max(1,min(epochs,5000))),'--batch',str(max(16,min(batch,1024)))]
    p=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.STDOUT)
    pidfile.write_text(str(p.pid))
    return {'started':True,'pid':p.pid,'epochs':epochs,'batch':batch}
