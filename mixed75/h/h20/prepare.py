"""Reproduce the H20 overlay in a fresh directory, without modifying an engine."""
from pathlib import Path
import argparse, tempfile, shutil, sys, subprocess

D = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path,help="clean H15 lab")
    parser.add_argument("output",type=Path,help="new overlay, outside base")
    parser.add_argument("--h",type=Path,default=D.parent,help="mixed75/h from 99ca4ad")
    parser.add_argument("--context",type=int,choices=(128,256,512),default=512)
    parser.add_argument("--compile",action="store_true")
    args = parser.parse_args()
    base, out, h = (p.resolve() for p in (args.base,args.output,args.h))
    if out.exists() or any(out.is_relative_to(p) for p in (base,D,h)):
        parser.error("output must be new and independent")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/"overlay"
        cmd=[sys.executable,"-B",h/"h19"/"prepare.py","--context",str(args.context)]
        subprocess.run(cmd+(["--compile"] if args.compile else [])+[base,stage],check=True)
        for name in ("d7.py","bank18.py","transfer18.py","council.py"):
            code=(D/"src"/name).read_bytes()
            compile(code,name,"exec")
            (stage/name).write_bytes(code)
        # Reuse the H19 journal and identity protocol without changing the verifier.
        for name in ("journal.py","session14.py","learner.inc","shortlist.cu"):
            if (D/"src"/name).read_bytes()!=(h/"h19"/"src"/name).read_bytes():
                raise ValueError("wrong H19 version for "+name)
        if args.compile:
            subprocess.run(["/usr/local/cuda-13.0/bin/nvcc","-Xcompiler","-fPIC","-O3","--shared",
                "--cudart=shared","-std=c++17","-arch=sm_75","-DH12_TEST=0","-Xptxas=-v",
                "-I"+str(h/"h12/cuda/policy/witness/span"),D/"src/candidate.cu","-o",stage/"candidate.so"],check=True)
        stage.rename(out)

if __name__=="__main__":
    main()
