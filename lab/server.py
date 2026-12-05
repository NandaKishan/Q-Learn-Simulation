"""Loopback-only presentation server. Each experiment has its own output directory."""
import time, json, mimetypes, threading, uuid, webbrowser, zipfile, shutil
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit,parse_qs
from .physics import ROOT
from .experiment import run,settings
from .networks import single_inference

BASE=ROOT/"results"/"phase3"

def serve(port,auto_open):
    job_lock=threading.Lock(); state_lock=threading.Lock(); jobs={}
    def launch(cfg):
        if not job_lock.acquire(blocking=False):return None
        key=uuid.uuid4().hex
        def emit(kind,value):
            with state_lock:jobs[key]["events"].append(dict(kind=kind,**value))
            if kind in ("identify","track","neural_cycle","challenge_cycle"):time.sleep(.45)  # Pace archived batches and virtual cycles for the presenter.
        with state_lock:jobs[key]=dict(events=[],status="running")
        def work():
            folder=BASE/key
            try:
                run(cfg,folder,emit)
                with state_lock:jobs[key]["status"]="complete"
            except Exception as exc:
                emit("error",dict(text=str(exc)))
                with state_lock:jobs[key]["status"]="failed"
            finally:job_lock.release()
        threading.Thread(target=work,daemon=True).start();return key
    class Handler(BaseHTTPRequestHandler):
        def reply(self,data,status=200,mime="application/json",download=None):
            self.send_response(status);self.send_header("Content-Type",mime);self.send_header("Content-Length",str(len(data)))
            self.send_header("Cache-Control","no-store")
            if download:self.send_header("Content-Disposition",f'attachment; filename="{download}"')
            self.end_headers();self.wfile.write(data)
        def do_POST(self):
            if self.path not in ("/api/run","/api/infer"):return self.send_error(404)
            host=self.headers.get("Host");origin=self.headers.get("Origin")
            if host not in (f"127.0.0.1:{port}",f"localhost:{port}") or (origin and origin!=f"http://{host}"):return self.send_error(403)
            try:
                length=int(self.headers.get("Content-Length",0))
                if not 1<=length<=65536:raise ValueError("Invalid request size")
                body=json.loads(self.rfile.read(length))
                if not isinstance(body,dict):raise ValueError("Expected a JSON object")
                if self.path=="/api/infer":
                    return self.reply(json.dumps(single_inference(body),allow_nan=False).encode())
                cfg=settings(body);key=launch(cfg)
                self.reply(json.dumps({"id":key} if key else {"error":"Another run is still computing."}).encode(),202 if key else 409)
            except (ValueError,TypeError) as e:self.reply(json.dumps({"error":str(e)}).encode(),400)
        def do_GET(self):
            address=urlsplit(self.path);path=address.path
            static={"/":"index.html","/app.js":"app.js","/style.css":"style.css","/phase2.html":"phase2.html"}
            if path in static:
                f=ROOT/"web"/static[path];return self.reply(f.read_bytes(),mime=mimetypes.guess_type(f)[0] or "text/plain")
            parts=path.strip("/").split("/")
            if len(parts)!=3 or parts[0]!="api":return self.send_error(404)
            _,action,key=parts
            if key!="demo" and (len(key)!=32 or any(x not in "0123456789abcdef" for x in key)):return self.send_error(404)
            folder=BASE/key
            if action=="events":
                with state_lock:
                    if key not in jobs:return self.send_error(404)
                    try:offset=max(0,int(parse_qs(address.query).get("after",["0"])[0]))
                    except ValueError:return self.send_error(400)
                    return self.reply(json.dumps(dict(status=jobs[key]["status"],events=jobs[key]["events"][offset:])).encode())
            if action in ("result","download"):
                if key in jobs and jobs[key]["status"]!="complete":return self.send_error(409)
                if not (folder/"phase3_summary.json").is_file():return self.send_error(404)
                if action=="result":return self.reply((folder/"dashboard.json").read_bytes())
                from io import BytesIO
                buf=BytesIO()
                with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
                    for f in sorted(folder.iterdir()):
                        if f.is_file():z.write(f,f.name)
                return self.reply(buf.getvalue(),mime="application/zip",download="Q-LEARN-"+key+".zip")
            self.send_error(404)
    server=ThreadingHTTPServer(("127.0.0.1",port),Handler)
    url=f"http://127.0.0.1:{port}/"
    print("Q-LEARN Control Lab:",url,flush=True)
    if auto_open:webbrowser.open(url)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
