"""Generate R6-compatible additive QSA IDs and a register-bounded W13 test build."""
from pathlib import Path
import hashlib, json
HERE=Path(__file__).resolve().parent
SRC=HERE.parents[1]/'H12-short'
BASE=HERE.parents[1]/'qwen4-35b-sm75-tp2-20261204/performance/tp2-H12-round6-engine-1216'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
original={
    'qsa12.so':'4a784a29a57b0804168248e166aa95c71300fc176bec7166c9379bd188be748b',
    'h11qsa.py':'b2556a4a79c8dce8a515d7f8f1e6c7241779629ca735a09364d35d68834e80ef',
    'h12_pairmix.so':'6ecc1d90c5576ceeb8fe6190d85da2fcbf708337c404b17ee63cbd89df509981',
    'mixwrap.py':'8f8f5ea3659d6fbcce4892c02425dfee7005c2210141cfb66ded4b4bec200764',
    'shard.so':'a69d00066d632848a285faaa539b762679293f765346ea526aec469d49cbc8a7',
    'ready.so':'feafa525a7c686472a77a9e0aefa2d7cc1591cb119cb8a4a243584df6f998ab9',
    'libqsa10.so':'600ec684dd0d99494624167ee0bda3060f127475a7b7288f713ad4f6b0b136af',
}
def verify():
    for path,hashcode in original.items():
        assert sha(BASE/path)==hashcode,path
