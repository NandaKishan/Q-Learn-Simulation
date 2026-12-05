"""Embed a completed run for a no-install presentation copy."""
from pathlib import Path
import argparse
p=argparse.ArgumentParser();p.add_argument("--run",default="results/phase3/demo");p.add_argument("--out",default="Q_LEARN_Neural_Replay.html")
args=p.parse_args();root=Path(__file__).resolve().parent;web=root/"web"
s=(web/"index.html").read_text().replace('<link rel="stylesheet" href="style.css">','<style>'+(web/"style.css").read_text()+'</style>')
data=(root/args.run/"dashboard.json").read_text().replace("<","\\u003c")
s=s.replace('<script src="app.js"></script>','<script>window.QLEARN_REPLAY='+data+';</script><script>'+(web/"app.js").read_text()+'</script>')
(root/args.out).write_text(s)
