"""Export an ordering hint for whole-prompt requests, independent of validation data."""
import json
from doc_report import candidates,state
import numpy as np
from pathlib import Path
import sys
a=np.load(state/'prefill_cal.npz')
alpha=float(sys.argv[1])
p={str(i):row.tolist() for i,row in zip(a['layers'],candidates(a,alpha))}
(Path(__file__).resolve().parents[2]/'results/documents.json').write_text(json.dumps(p)+'\n')
