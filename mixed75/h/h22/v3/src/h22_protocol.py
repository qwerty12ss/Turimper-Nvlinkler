"""Private controller. Every transaction is tied to the H19 ticket and its scope."""
from pathlib import Path
import hashlib,hmac,json,os,re,struct,time
from collections import OrderedDict
import session14 as auth

def sha(ids):
    return hashlib.sha256(struct.pack('<%di'%len(ids),*ids)).hexdigest()

def send(root,what,obj):
    buf=json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)
    signed=auth.mac(auth.read_key(),'h22/v1',what,str(root),buf)
    dst=root/('h22.'+what)
    tmp=dst.with_suffix('.tmp.'+what)
    with tmp.open('x') as out:out.write(signed+'\n'+buf)
    tmp.replace(dst)

def read(root,what):
    p=root/('h22.'+what)
    if not p.exists():return None
    if p.is_symlink() or p.stat().st_size>1048576:raise ValueError('bad ticket size')
    signature,buf=p.read_text().split('\n',1)
    if not hmac.compare_digest(signature,auth.mac(auth.read_key(),'h22/v1',what,str(root),buf)):
        raise ValueError('bad lab signature')
    return json.loads(buf)

def offer(path,ticket,bits,rate=1.,loss='soft',period=128,scope='project',det=True,sample=False,defer=False):
    if not bits:return
    if ticket is None:raise ValueError('missing H19 ticket')
    assert bits in range(1,512) and rate in [.25,.5,1.,2.,4.] and loss in ('hard','soft','hidden','hybrid','edge','rank','gap')
    assert period in (0,32,64,128,256,512) and scope in ('single','session','project')
    send(path,'grant',dict(bits=bits,rate=rate,loss=loss,period=period,scope=scope,det=det,sample=sample,
        defer=bool(defer),ticket=ticket.nonce,project=ticket.project,session=ticket.session,generation=ticket.generation))

def fetch(root,nonce):
    req=read(root,'grant')
    if req is None:return
    if not nonce or not hmac.compare_digest(req['ticket'],nonce):raise ValueError('H22 request identity mismatch')
    return req

def authorize(c,r,ack):
    if not ack or c['ticket']!=r['ticket'] or ack.get('ticket')!=r['ticket']:return False
    if not c.get('defer'):return ack=={k:r[k] for k in ('ticket','prefix','tokens')}
    n=r['tokens']
    return 0<=ack.get('length',-1)-n<=8 and ack.get('proofs',{}).get(str(n))==r['prefix']

def accept(path,ids,finish,timeout=20,drain=False):

    tic=time.perf_counter()
    cfg=read(path,'grant')
    if cfg is None:return {}
    if finish not in ('stop','tool_calls'):raise ValueError('incomplete answer')
    if cfg.get('defer') and not drain:
        packed=struct.pack('<%di'%len(ids),*ids)
        proofs={str(n):hashlib.sha256(memoryview(packed)[:n*4]).hexdigest()
                for n in range(max(0,len(ids)-8),len(ids)+1)}
        send(path,'ack',dict(ticket=cfg['ticket'],length=len(ids),proofs=proofs))
        return dict(queued=True,ack_ms=1000*(time.perf_counter()-tic))
    while time.perf_counter()-tic<timeout:
        r=read(path,'result')
        if r is not None:break
        time.sleep(.002)
    else:raise TimeoutError('no training confirmation')
    if 'failure' in r:raise RuntimeError(('H22 training failure',r['failure']))
    n=r['tokens']
    if not (r['ticket']==cfg['ticket'] and 0<=n<=len(ids) and hmac.compare_digest(sha(ids[:n]),r['prefix'])):
        raise ValueError(('learning beyond delivered prefix',len(ids),n))
    if cfg.get('defer'):
        if r['rows'] and not authorize(cfg,r,read(path,'ack')):raise ValueError('bad deferred receipt')
    else:send(path,'ack',dict(ticket=r['ticket'],prefix=r['prefix'],tokens=n))
    summary={k:v for k,v in r.items() if k not in ('prefix','ticket')}
    summary['wait_ms']=round((time.perf_counter()-tic)*1000,3)
    print('H22',path.name,cfg['bits'],r['source'],n,r['packets'],r['publishes'],r['skips'],r['ms'],r['rms'],flush=True)
    return summary

class Store:
    def __init__(self,capacity=32):
        self.items=OrderedDict()
        self.pending=None
        self.capacity=capacity
    def keys(self,c):
        variant=(c['bits'],c['rate'],c['loss'],c['scope'],c['project'],c['generation'])
        return (*variant,c['session']),(*variant,None)
    def start(self,c):
        if c['scope']=='single':return 'empty',None
        s,p=self.keys(c)
        for label,key in [('session',s),('project',p)]:
            if key==p and c['scope']!='project':continue
            if key in self.items:
                self.items.move_to_end(key)
                return label,self.items[key]
        return 'empty',None
    def flush(self):
        if self.pending is None:return False
        path,c,r,data=self.pending
        self.pending=None
        if not r['rows'] or c['scope']=='single':return False
        ack=read(path,'ack')
        if not authorize(c,r,ack):return False
        s,p=self.keys(c)
        for key in ([p,s] if c['scope']=='project' else [s]):
            self.items[key]=data
            self.items.move_to_end(key)
        while len(self.items)>self.capacity:self.items.popitem(last=False)
        return True
