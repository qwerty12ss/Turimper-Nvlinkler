"""Log the SASS words rather than nondeterministic ELF build IDs."""
import os,subprocess,re,hashlib,csv
from pathlib import Path
assert __debug__
top=Path(os.environ['B'])
with open('repeat/code.csv','w') as f:
    out=csv.writer(f);out.writerow(['lib','instructions','sha256','rebuilt_sha256'])
    for name in ['pp17_scan.so','pp17_index.so']:
        hashes=[]
        for p in (top/'candidate',top/'second/candidate'):
            text=subprocess.check_output(['cuobjdump','-sass',str(p/name)],text=True)
            words=re.findall(r'/\* (0x[0-9a-f]{16}) \*/',text)
            hashes.append(hashlib.sha256(''.join(words).encode()).hexdigest())
        assert len(words)>50 and hashes[0]==hashes[1]
        out.writerow([name,len(words)//2,*hashes])
