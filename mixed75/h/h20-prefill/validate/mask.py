import os,ast,types,inspect,textwrap
from pathlib import Path
src=(Path(os.environ['W'])/'.build/site/vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py').read_text()
s=next(n for n in ast.parse(src).body if getattr(n,'name','')=='HummingIndexedExperts')
f=next(x for x in s.body if getattr(x,'name','')=='apply')
code=textwrap.dedent('\n'.join(src.splitlines()[f.lineno-1:f.end_lineno]))
s=Path('src/act20.py').read_text()
exec('if True:\n'+s[s.index('    loc='):s.index('    env=dict')])
compile('from __future__ import annotations\n'+code,'precheck.py','exec')
print('OK')
