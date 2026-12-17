from pathlib import Path
import os
d=Path(__file__).parent
s=(Path(os.environ['h'])/'h12/cuda/draftmath/static15/static15.cu').read_text()
s=s.replace('../head14/','head14/')
s=s[:s.index('// WIDE follows')]+s[s.index('extern "C" int pre15'):s.index('extern "C" int gemm15')]
assert s.count('((m*16+row)*kt+chunk)')==2
s=s.replace('((m*16+row)*kt+chunk)','(((kt==2)?((row/4)*2048+m*4+(row&3)):(m*16+row))*kt+chunk)')
s=s.replace('pre15(', 'pre19(')
(d/'hcpack.cu').write_text(s)
