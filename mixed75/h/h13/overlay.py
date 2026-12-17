"""Produce a separate H13 source delta from a compatible H12 R6 lab copy."""
import argparse,hashlib,json,os,subprocess
from pathlib import Path
here=Path(__file__).resolve().parent
def sha(data):return hashlib.sha256(data).hexdigest()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('lab_r6',type=Path)
    parser.add_argument('new_delta',type=Path)
    args=parser.parse_args()
    base=args.lab_r6.resolve(strict=True)
    out=args.new_delta.resolve()
    if out==base or out.is_relative_to(base) or out.exists():
        raise ValueError('Choose a new directory outside the source tree')
    manifest=json.loads((here/'overlay.json').read_text())
    payload={}
    for rel,item in manifest.items():
        relpath=Path(rel)
        if relpath.is_absolute() or '..' in relpath.parts:raise ValueError(rel)
        if 'before' in item:
            src=(base/relpath).read_bytes()
            if sha(src)!=item['before']: raise ValueError('Unexpected base '+rel)
        else:
            local=(here/item['source']).resolve(strict=True)
            if not local.is_relative_to(here):raise ValueError(rel)
            src=local.read_bytes()
            if sha(src)!=item['after']: raise ValueError('Changed payload '+rel)
        payload[rel]=src
    out.mkdir(mode=0o700)
    for rel,src in payload.items():
        (out/rel).parent.mkdir(parents=True,exist_ok=True)
        (out/rel).write_bytes(src)
    subprocess.run(['patch','--batch','--fuzz=0','-s','-p1'],input=(here/'engine.patch').read_bytes(),cwd=out,check=True)
    for rel,item in manifest.items():
        if sha((out/rel).read_bytes())!=item['after']:raise ValueError('Patch mismatch '+rel)
    print('H13 sources verified:',len(manifest))
if __name__=='__main__':
    os.umask(0o077)
    main()
