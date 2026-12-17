"""Compile dynamically composed functions and check hooks without touching weights or a service."""
import ast,os,sys,types,tempfile
from pathlib import Path
w=Path(__file__).parent.resolve()
os.environ.update(X18=str(w),N20='0',H19_MASK='11')
p=w/'historical.py'
s=p.read_text()
s=s.replace("assert Path.cwd()==Z and not (Z/'STOP').exists() and (D/'data/short-kl.csv').is_file()","assert Path.cwd()==Z")
s=s.replace("src=src.replace(\"tp2-H15",'''src=src.replace("(E/'state/key').read_text()","'dry'").replace('key=read_key()', 'key=bytes(32)')
src=src.replace("tp2-H15''')
s=s.replace("if __name__=='__main__':main()", "assert 'h22' in run.__code__.co_names and 'accept' in run.__code__.co_names")
exec(compile(s,'check.py','exec'))
print('historical syntax OK',R)
