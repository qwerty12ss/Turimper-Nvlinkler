import os,shutil
from pathlib import Path
src=Path(os.environ['es'])
dst=Path(os.environ['eng'])
assert dst!=src and dst.name.startswith('tp2-H11-tests-') and (dst/'STOP').exists()
s=(src/'mixed.py').read_text()
s=s.replace(' packed=torch.from_file(str(file),size=file.stat().st_size,dtype=torch.uint8).cuda()',""" global encoded
 from scale2 import Scales
 encoded=Scales(here,rank,meta,file)""")
s=s.replace('views=tuple(packed[a:a+b].view(getattr(torch,dtype)).view(shape) for a,b,dtype,shape in meta[str(l)])','views=encoded.views[l]')
s=s.replace('packed.numel()','encoded.block.numel()')
s=s.replace(' return logical,(tasks,count)',' encoded.decode(l,tasks,count)\n return logical,(tasks,count)')
s=s.replace(' z=radix.invoke',' if weights: encoded.decode(l)\n z=radix.invoke')
assert 'packed.' not in s and s.count('encoded.decode(')==2
compile(s,'mixed.py','exec')
shutil.copyfile(Path(__file__).with_name('scale2.py'),dst/'scale2.py')
shutil.copyfile(Path(os.environ['lab'])/'private_path',dst/'scale_path')
(dst/'mixed.py').write_text(s)
