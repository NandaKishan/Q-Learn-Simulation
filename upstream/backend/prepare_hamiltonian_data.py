from __future__ import annotations
import json, zipfile
from pathlib import Path
import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)


def decode_uint_to_bits(x: int, n=51):
    return np.array([(x >> (n-1-j)) & 1 for j in range(n)], dtype=np.uint8)


def parse_51(zip_path):
    rows=[]
    with zipfile.ZipFile(zip_path) as z:
        for name in sorted(z.namelist()):
            if not name.endswith('.mat'): continue
            stem=Path(name).stem
            t_us=int(stem.replace('DataHLBicL51Ions',''))
            raw=sio.loadmat(z.open(name), squeeze_me=True, struct_as_record=False)['dataT']
            for cell_id, cell in enumerate(np.ravel(raw)):
                cell=np.asarray(cell)
                # Each cell is [setting_id, shot_1, ..., shot_50].
                for r in range(cell.shape[0]):
                    setting_id=int(cell[r,0])
                    for shot in range(1, cell.shape[1]):
                        code=int(cell[r,shot])
                        rows.append((t_us,cell_id,setting_id,shot,code))
    return rows


def parse_state12(zip_path):
    rows=[]
    with zipfile.ZipFile(zip_path) as z:
        for name in sorted(z.namelist()):
            if not name.endswith('.mat'): continue
            state=Path(name).parts[0]
            raw=sio.loadmat(z.open(name), squeeze_me=True, struct_as_record=False)['dataT']
            for cell_id, cell in enumerate(np.ravel(raw)):
                cell=np.asarray(cell)
                for r in range(cell.shape[0]):
                    t_us=int(cell[r,0])
                    for shot in range(1, cell.shape[1]):
                        code=int(cell[r,shot])
                        rows.append((state,Path(name).stem,cell_id,t_us,shot,code))
    return rows


if __name__ == '__main__':
    z51=DATA/'DataHLBicL51Ions.zip'
    z12=DATA/'state1_2.zip'
    if not z51.exists(): raise SystemExit(f'Missing {z51}')
    r51=parse_51(z51)
    # Store compactly as NPZ: 40,000 raw 51-bit measurement outcomes.
    codes=np.array([r[4] for r in r51], dtype=np.uint64)
    times=np.array([r[0] for r in r51], dtype=np.int32)
    cells=np.array([r[1] for r in r51], dtype=np.int16)
    settings=np.array([r[2] for r in r51], dtype=np.int16)
    shots=np.array([r[3] for r in r51], dtype=np.int16)
    np.savez_compressed(OUT/'hamiltonian_51_raw.npz', codes=codes,times_us=times,cells=cells,settings=settings,shots=shots)
    manifest={
      'source':'Zenodo 10.5281/zenodo.17750419',
      'dataset':'DataHLBicL51Ions',
      'physical_system':'51 trapped 40Ca+ ions',
      'n_measurement_outcomes':int(len(codes)),
      'n_times':int(len(np.unique(times))),
      'times_us':sorted(map(int,np.unique(times))),
      'n_cells':int(len(np.unique(cells))),
      'n_settings':int(len(np.unique(settings))),
      'shots_per_setting':50,
      'encoding':'each outcome is a 51-bit computational measurement encoded as an integer; first column in each MAT cell is the setting id.'
    }
    (OUT/'hamiltonian_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2))
    if z12.exists():
      r12=parse_state12(z12)
      print(f'10-ion state1_2: {len(r12):,} raw outcomes')
