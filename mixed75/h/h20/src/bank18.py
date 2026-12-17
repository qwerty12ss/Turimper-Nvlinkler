"""Private, local single-writer client for one SM75 TP2 request at a time."""
from pathlib import Path
import contextlib,os,secrets,sqlite3,stat,time
import session14 as auth
import transfer18 as wire, council
from dataclasses import dataclass

def blend(a,b,rate):
    return wire.VECTOR.pack(*(x+rate*(y-x) for x,y in zip(wire.VECTOR.unpack(a),wire.VECTOR.unpack(b))))
def temper(a,weight,scale,limit):
    x=wire.VECTOR.unpack(a)
    return wire.VECTOR.pack(*(v*weight if j%32<16 else min(limit,v*scale) for j,v in enumerate(x)))
@dataclass
class Ticket:
    project:str
    session:str
    generation:int
    initial:bytes
    source:str
    nonce:str
    headers:dict
    closed:bool=False

class Bank:
    def __init__(self,key,mode,folder=None,*,experts=0,limit=4096,ttl=86400,namespace='sm75-q4-h19-v1',clock=time.time):
        if not isinstance(key,bytes) or len(key)!=32 or mode not in ('S','P','SP','D') or limit<2 or ttl<=0:raise ValueError('bad bank settings')
        self.experts=experts
        self.empty=council.initial(experts) if experts else wire.ZERO
        if experts:namespace+=':council-v1:'+str(experts)
        self.key=key;self.mode=mode;self.name=namespace;self.clock=clock;self.limit=limit;self.ttl=ttl
        name=':memory:'
        if folder is not None:
            p=Path(folder)
            p.mkdir(mode=0o700,parents=True,exist_ok=True)
            if not wire.valid(p):raise PermissionError('use a private directory')
            name=p/'profiles19.db'
            fd=os.open(name,os.O_NOFOLLOW|os.O_CREAT|os.O_RDWR,0o600)
            try:
                s=os.fstat(fd)
                if not stat.S_ISREG(s.st_mode) or s.st_nlink!=1 or s.st_uid!=os.geteuid() or s.st_mode&0o077:raise PermissionError('unsafe profile')
            finally:os.close(fd)
        self.db=sqlite3.connect(name,isolation_level=None)
        self.db.executescript('''PRAGMA secure_delete=ON;
          CREATE TABLE IF NOT EXISTS profiles(k TEXT PRIMARY KEY, parent TEXT, x BLOB, last REAL);
          CREATE TABLE IF NOT EXISTS generation(g INTEGER);
          INSERT INTO generation SELECT 0 WHERE NOT EXISTS (SELECT 1 FROM generation);''')
    def close(self):self.db.close()
    @contextlib.contextmanager
    def _transaction(self):
        self.db.execute('BEGIN IMMEDIATE')
        try:yield
        except BaseException:
            self.db.rollback();raise
        else:self.db.commit()
    def _id(self,user,project,session):
        if not all(isinstance(s,str) and s.strip() for s in (user,project,session)):raise ValueError('missing trusted identity')
        p=auth.mac(self.key,self.name,self.mode,'project',user,project)
        return p,auth.mac(self.key,self.name,self.mode,'session',p,session)
    def _get(self,key):
        row=self.db.execute('SELECT x FROM profiles WHERE k=? AND last>?',(key,self.clock()-self.ttl)).fetchone()
        if row and not wire.good(row[0]):raise ValueError('invalid stored adapter')
        return row[0] if row else None
    def _gen(self):return self.db.execute('SELECT g FROM generation').fetchone()[0]
    def _prune(self):
        self.db.execute('DELETE FROM profiles WHERE last<=?',(self.clock()-self.ttl,))
        self.db.execute('DELETE FROM profiles WHERE rowid IN (SELECT rowid FROM profiles ORDER BY last DESC,rowid DESC LIMIT -1 OFFSET ?)',(self.limit,))
    def reset(self,user,project,session=None):
        p,s=self._id(user,project,'-' if session is None else session)
        with self._transaction():
            if session is None:self.db.execute('DELETE FROM profiles WHERE parent=?',(p,))
            else:self.db.execute('DELETE FROM profiles WHERE k=?',(s,))
            self.db.execute('UPDATE generation SET g=g+1')
    def begin(self,user,project,session,authorization,salt,public=None):
        p,s=self._id(user,project,session)
        with self._transaction():
            g=self._gen()
            local=self._get(s) if self.mode!='P' else None
            global_=self._get(p) if self.mode!='S' else None
        if local is not None:
            x,source=local,'session'
            if self.mode=='D':x=council.transfer(x) if self.experts else temper(x,.8,.25,16)
        elif global_ is not None:x,source=(council.transfer(global_) if self.experts else temper(global_,.5,.25,16)),'project'
        else:x,source=self.empty,'empty'
        self._validate(x)
        key=auth.read_key()
        if key is None:raise ValueError('missing lab signing key')
        account=auth.mac(self.key,'h18/tokenizer',user,project,session)
        proof=auth.issue(key,user,account,authorization,salt,public)
        scope=auth.verify(key,proof,authorization,salt,public)
        nonce,grant=wire.offer(key,scope,x)
        return Ticket(p,s,g,x,source,nonce,{auth.HEADER:proof,wire.HEADER:grant})
    def _validate(self,x):
        if not (council.valid(x,self.experts) if self.experts else len(x)==wire.VECTOR.size and wire.good(x)):
            raise ValueError("unexpected adapter")
    def finish(self,t,reason,timeout=2,delivered=None):
        if t.closed:raise ValueError('already finished')
        t.closed=True
        try:
            if reason not in ('stop','tool_calls'):return None
            x=wire.fetch(t.nonce,timeout,delivered)
            self._validate(x)
            if x==t.initial:return x
            with self._transaction():
                if self._gen()!=t.generation:raise ValueError('stale feedback')
                def save(k,y):
                    if not wire.good(y):raise ValueError('invalid adapter')
                    self.db.execute('INSERT OR REPLACE INTO profiles VALUES (?,?,?,?)',(k,t.project,y,self.clock()))
                if self.mode!='S':
                    prior=self._get(t.project)
                    save(t.project,(council.transfer(prior,x) if self.experts else blend(prior,x,.25)) if prior else x)
                if self.mode!='P':save(t.session,x)
                self.db.execute('UPDATE generation SET g=g+1')
                self._prune()
            return x
        finally:wire.discard(t.nonce)
