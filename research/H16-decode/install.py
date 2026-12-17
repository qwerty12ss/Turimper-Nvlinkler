import os
from pathlib import Path
D,Z,L=[Path(os.getenv(k)) for k in ('D','Z','L')]
src=(L/'src/active15final.py').read_text()
assert (Z/'active14.py').read_text()==src
code=src.replace('    global tail_end','''    global watch16
    watch16=attach16(p,cfg['trace16']) if 'trace16' in cfg else None
    global tail_end''').replace('    if tail_end is not None:', '''    if watch16 is not None:
        watch16()
    if tail_end is not None:''')
code+='\n'+(D/'observe.py').read_text()
compile(code,'active14.py','exec')
f=Z/'active16.tmp'
f.write_text(code)
f.replace(Z/'active14.py')
