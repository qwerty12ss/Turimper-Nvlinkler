"""Pack D once per logical TP rank, on a single SM75 GPU."""
import argparse, hashlib, json, os
from pathlib import Path
import numpy as np
from extract import HERE, N, mask

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('scratch',type=Path)
    parser.add_argument('packs',type=Path)
    args=parser.parse_args()
    args.packs.mkdir(parents=True,exist_ok=True)
    data=args.scratch/'experts.u8'
    if sha(data)!=(HERE/'experts.sha256').read_text().split()[0]:
        raise ValueError('Extracted donor mismatch')
    import torch
    from engine import radix
    if torch.cuda.get_device_capability()!=(7,5):
        raise RuntimeError('Use the pinned SM75 environment')
    nv=np.memmap(data,mode='c',dtype=np.uint8,shape=(3072,3,N))
    manifest={}
    for rank in (0,1):
        meta={}
        offset=0
        path=args.packs/f'pack30-{rank}'
        with path.open('xb') as f:
            for layer,ids in enumerate(mask()):
                if not ids: continue
                tensors=radix.prepare(nv[offset:offset+len(ids)],rank)
                offset+=len(ids)
                meta[layer]=[]
                for w in tensors:
                    f.write(bytes(-f.tell()%256))
                    meta[layer].append([f.tell(),w.nbytes,str(w.dtype).split('.')[-1],list(w.shape)])
                    w.contiguous().view(torch.uint8).cpu().numpy().tofile(f)
            assert offset==3072 and f.tell()==2717947712
        manifest[path.name]=sha(path)
        path=args.packs/f'packed30-{rank}.json'
        with path.open('x') as out:
            json.dump(meta,out)
        manifest[path.name]=sha(path)
        print('Rank',rank,manifest,flush=True)
    pin=HERE/'packs.json'
    if pin.exists() and manifest!=json.loads(pin.read_text()):
        raise RuntimeError('Packed weights differ from pinned D')
    with (args.packs/'packs.json').open('x') as out:
        json.dump(manifest,out,indent=2)
        out.write('\n')

if __name__=='__main__':
    os.umask(0o077)
    main()
