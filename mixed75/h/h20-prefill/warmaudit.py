"""Direct warm-path byte comparison on each rank against the same H17 cached prefix."""
import states
def audit_tail(k):
    for rank in [0,1]:
        (raw/f'anchor{rank}-{1024*k}-{1024*k}').mkdir(exist_ok=True)
    tag=f'tailk{k}m0'
    a=obs(tag,k,0,'audit',1,watch=1,keep=1)[0]
    coldcontrol=read(U/'results'/f'finalk{k}m0/results.jsonl')[1]
    compare(coldcontrol,a)
    for p in ['tail','tailagain']:
        b=obs(f'{p}k{k}m5883',k,5883,'audit',1,watch=2,keep=1)[0]
        compare(a,b)
        subprocess.run([sys.executable,'-B','states.py',tag,f'{p}k{k}m5883'],cwd=F,check=True)
    release(k)
