from pathlib import Path
import ctypes as C,json,sys
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
from engine import STATE,torch
out=STATE/'sprint'
lab=root/'experiments/boost'
exec((lab/'ranking.py').read_text())
rank_test(*sys.argv[1:2])
