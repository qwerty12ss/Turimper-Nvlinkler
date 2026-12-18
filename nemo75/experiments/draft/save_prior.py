"""Save a sorted set of seen ID numbers, never ordered text or user traffic."""
from pathlib import Path
import numpy as np
import json
root=Path(__file__).resolve().parents[2]
train=np.load(Path.home()/'.local/state/nemo75/prof/probe_train.npy')
ids=np.unique(train[:,4].astype(int)).tolist()
assert all(0<=i<262144 for i in ids)
(root/'results/shortlist.json').write_text(json.dumps(ids)+'\n')
