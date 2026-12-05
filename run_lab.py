import os
# Tiny SVDs and sparse operations benefit from single-threaded linear algebra on laptops.
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[name]="1"
import argparse,json
from pathlib import Path
from lab.physics import ROOT
from lab.experiment import run

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--config",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--serve",action="store_true");p.add_argument("--port",type=int,default=8765);p.add_argument("--open",action="store_true")
    args=p.parse_args()
    if args.serve:
        from lab.server import serve
        serve(args.port,args.open)
    else:
        from datetime import datetime
        out=args.out or (ROOT/"results"/"phase3"/datetime.now().strftime("run-%Y%m%d-%H%M%S-%f"))
        if out.exists() and any(out.iterdir()): p.error("Choose a new or empty output folder")
        run(json.loads(args.config.read_text()) if args.config else {},out,
            lambda kind,value:print(kind,{k:v for k,v in value.items() if not isinstance(v,(list,dict))},flush=True))
        print("Saved",out)
