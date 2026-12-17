"""Make an opt-in patch relative to the frozen H19 auxiliary source. Never apply it in place."""
from pathlib import Path
import difflib,hashlib,ast
base=Path(__file__).resolve().parents[1]
p=base.parent/'qwen4-35b-sm75-tp2-20261204/performance'
old=p/'tp2-window19-aux-1216';new=p/'tp2-qexact-1216'
files=['addr75.py','.build/site/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py','exact_adapter.py']
content=[]
for f in files:
 a=(old/f).read_text() if (old/f).exists() else ''
 b=(new/f).read_text()
 if f=='exact_adapter.py':
  assert not a
  # The source used in the test gates on the captured experimental arms.
  assert b==(base/'lab'/f).read_text()
 ast.parse(b)
 d=list(difflib.unified_diff(a.splitlines(True),b.splitlines(True),fromfile='a/'+f if a else '/dev/null',tofile='b/'+f))
 assert d and sum(s.startswith('-') for s in d)<3, f
 content.extend(d)
(base/'integration.patch').write_text(''.join(content))
