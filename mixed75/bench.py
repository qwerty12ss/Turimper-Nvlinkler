"""One real image task per invocation. Use a dedicated server started with --benchmark."""
from pathlib import Path
import argparse, json, os, secrets, sys, tempfile
import requests

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from inputs import prepare
from run import measure

def main():
    parser=argparse.ArgumentParser()
    for name in ('image','corpus','task','target'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--context',type=int,choices=(128,256,512),required=True)
    parser.add_argument('--port',type=int,default=8000)
    args=parser.parse_args()
    messages,expected=prepare(args)
    out=ROOT/'runs'
    out.mkdir(exist_ok=True)
    dst=Path(tempfile.mkdtemp(prefix=f'D{args.context}-',dir=out))
    with requests.Session() as session:
        session.trust_env=False
        session.headers['Authorization']='Bearer '+os.environ['VLLM_API_KEY']
        result=measure(session,'http://127.0.0.1:'+str(args.port),messages,expected,
                       args.context,dst,'answer',cache_salt=secrets.token_hex(24))
    (dst/'metrics.json').write_text(json.dumps(result,indent=2))
    print(dst, json.dumps(result,indent=2))
if __name__=='__main__':
    os.umask(0o077)
    main()
