from pathlib import Path
import struct
S=Path('../qwen4-35b-sm75-tp2-20261204/performance/tp2-ncu-5-1214/control')
for name in ['jsonedit','diffedit','last']:
 for rank in [0,1]:
  d=S/f'sample-{name}-{rank}'
  ids=struct.unpack('64i',(d/'0').read_bytes())
  fmt=struct.unpack('256i',(d/'2').read_bytes())
  for label,a in [('NV',[i for i in sorted(set(ids)) if fmt[i]>=0]),('FP',[i for i in sorted(set(ids)) if fmt[i]<0])]:
   print(name,rank,label,len(a),sum(ids.count(i) for i in a),[ids.count(i) for i in a])
