from pathlib import Path
import os,re
y=Path(os.environ['Y'])
for i in [0,2,3,4,5]:
    code=(y/f'd{i}.cu').read_text()
    p=code.index("    __shared__ __align__(16) half Q_smem");header,code=code[:p],code[p:]
    code=re.sub(r'd0\s*=\s*\(tid\s*&\s*3\)\s*\*\s*64','d0=(tid&3)*16',code)
    code=code.replace('idx=ii^(tid&3)','idx=ii*4')
    assert code.count('d0=(tid&3)*16')==1
    assert code.count('idx=ii*4')>=4
    (y/f'g{i}.cu').write_text(header+code)
