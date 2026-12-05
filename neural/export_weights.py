"""Convert these two SHA-pinned CPU float32 state dictionaries without importing PyTorch."""
import collections
import hashlib
import io
import pickle
from pathlib import Path
import zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def rebuild(storage,offset,shape,stride,*_):
    if offset!=0 or tuple(s//4 for s in storage.reshape(shape).strides)!=stride:
        raise ValueError("Expected a contiguous tensor")
    return storage.reshape(shape)

class Reader(pickle.Unpickler):
    def find_class(self,module,name):
        allow={("collections","OrderedDict"):collections.OrderedDict,("torch","FloatStorage"):"float32",
               ("torch._utils","_rebuild_tensor_v2"):rebuild}
        if (module,name) not in allow:raise ValueError("Unsupported checkpoint object")
        return allow[module,name]
    def persistent_load(self,record):
        tag,dtype,key,_,size=record
        if tag!="storage" or dtype!="float32" or not key.isdigit():raise ValueError("Unexpected storage")
        raw=self.archive.read(self.prefix+"data/"+key)
        if len(raw)!=size*4:raise ValueError("Wrong storage length")
        return np.frombuffer(raw,dtype="<f4")

def read_weights(name,digest):
    path=ROOT/"upstream"/"models"/(name+".pt")
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError("Unexpected checkpoint SHA-256")
    with zipfile.ZipFile(path) as z:
        key=next(n for n in z.namelist() if n.endswith("/data.pkl"))
        u=Reader(io.BytesIO(z.read(key)));u.archive=z;u.prefix=key[:-8]
        if z.read(u.prefix+"byteorder")!=b"little":raise ValueError("Unexpected byte order")
        obj=u.load()
        weights=obj.get("model",obj)
    return weights

def convert(name,digest):
    weights=read_weights(name,digest)
    np.savez_compressed(ROOT/"neural"/(name+".npz"),**weights)
    print(name,sum(x.size for x in weights.values()),"parameters",digest)

if __name__=="__main__":
    import json
    for name,digest in json.loads((ROOT/"neural"/"checkpoints.json").read_text()).items():convert(name,digest)
