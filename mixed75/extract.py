"""Read only selected, already quantized experts. No pickle or remote imports."""
from pathlib import Path
import argparse, hashlib, json, os, re
import numpy as np

HERE = Path(__file__).resolve().parent
N = 524288 + 65536 + 4

def mask():
    ids = json.loads((HERE / 'mask30.json').read_text())
    assert len(ids)==40 and not ids[0] and not ids[39]
    assert all(v==sorted(set(v)) and all(0<=e<256 for e in v) for v in ids)
    assert sum(map(len,ids))==3072
    return ids

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('donor',type=Path)
    parser.add_argument('scratch',type=Path)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True,exist_ok=True)
    ids=mask()
    slots={(l,e):i for i,(l,e) in enumerate((l,e) for l,row in enumerate(ids) for e in row)}
    data=args.scratch/'experts.u8'
    with data.open('xb') as fd:
        fd.truncate(len(slots)*3*N)
    dst=np.memmap(data,mode='r+',dtype=np.uint8,shape=(len(slots),3,N))
    done=np.zeros((len(slots),3,3),bool)
    pattern=re.compile(r'model.language_model.layers\.(\d+)\.mlp.experts\.(\d+)\.(gate|up|down)_proj\.(weight|weight_scale|weight_scale_2)')
    index=json.loads((args.donor/'model.safetensors.index.json').read_text())['weight_map']
    shards={v for k,v in index.items() if (m:=pattern.fullmatch(k)) and (int(m[1]),int(m[2])) in slots}
    for name in sorted(shards):
        if Path(name).name!=name or not name.endswith('.safetensors'):
            raise ValueError(name)
        with (args.donor/name).open('rb') as fd:
            size=int.from_bytes(fd.read(8),'little')
            if not 0<size<100_000_000: raise ValueError(name)
            h=json.loads(fd.read(size))
            base=fd.tell()
            for k,v in sorted(h.items(),key=lambda i:i[1].get('data_offsets',[0])[0]):
                m=pattern.fullmatch(k)
                if not m: continue
                i=slots.get((int(m[1]),int(m[2])))
                if i is None: continue
                j=['gate','up','down'].index(m[3])
                q=['weight','weight_scale','weight_scale_2'].index(m[4])
                start,end=v['data_offsets']
                off=(0,524288,589824)[q]
                size=(524288,65536,4)[q]
                if end-start!=size or done[i,j,q]: raise ValueError(k)
                fd.seek(base+start)
                if fd.readinto(dst[i,j,off:off+size])!=size: raise EOFError(k)
                done[i,j,q]=True
        print(name,int(done.sum()),flush=True)
    if not done.all(): raise ValueError('Missing weights or scales')
    dst.flush()
    with data.open('rb') as fd:
        sha=hashlib.file_digest(fd,'sha256').hexdigest()
    pin=HERE/'experts.sha256'
    if pin.exists() and sha!=pin.read_text().split()[0]:
        raise ValueError('Donor mismatch')
    (args.scratch/'experts.sha256').write_text(sha+'  experts.u8\n')
    print(sha)

if __name__=='__main__':
    os.umask(0o077)
    main()
