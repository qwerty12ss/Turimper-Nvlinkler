"""Private H11K, local archive and token-count controls. No file writes."""
from pathlib import Path
import base64, gzip, hashlib, json, os, sys, time
from dataclasses import dataclass
from itertools import chain

DIR=Path(__file__).resolve().parent
PERF=DIR.parents[2]/'reports/qwen4-35b-sm75-tp2-20261204/performance'
ENG=PERF/'tp2-H11-H11K-engine-1216'
ARCHIVE=PERF/'tp2-long-1213/data'
REFERENCE=PERF/'weicj-fp8-repeat-tp2-20261211'
ALT=PERF/'tp2-alesha-1213/src/terminal/tools/qwen35/pictures/big1024.png'
ALT_SHA='e8b69d084e7b22fb46c5803d5f5d75668ce156bd3fd2a7ba1a8224182c9cf246'
os.environ['TIKTOKEN_CACHE_DIR']=''
sys.path[:0]=[str(REFERENCE),str(ARCHIVE.parent)]
import materials as mat
from tasks import component,extra
mat.tasks.update(extra)

ident='Назови по-русски животное на последней иллюстрации. Ответь одним словом.'
judge='Если на последнем изображении счёт, ответь только числом общей суммы. Иначе назови животное по-русски одним словом.'
resume='Взгляни на иллюстрацию ещё раз. Какое это животное? Ответь одним словом.'
@dataclass(frozen=True)
class Case:
    label:str
    images:str='F'
    task:str=ident
    effort:str='high'
    salt:int=0
    cancel:bool=False

def cases(cancel):
    seq=[Case('cold'),Case('repeat'),Case('edit','F',judge),Case('replace','I',judge),
         Case('add','IF',judge),Case('low','IF',judge,'low'),Case('high_again','IF',judge)]
    if cancel:
        seq.extend([Case('cancel','F',resume,cancel=True),Case('retry','F',resume)])
    seq.extend([Case('isolated',salt=1),Case('repeat_isolated',salt=1)])
    return seq

class Data:
    def __init__(self):
        raw=gzip.decompress((ARCHIVE/'128.jsonedit.txt.gz').read_bytes())
        meta=json.loads((ARCHIVE/'128.jsonedit.input.json').read_text())
        images={'F':(ARCHIVE/'fox.png').read_bytes(),'I':ALT.read_bytes()}
        assert mat.sha(raw)==meta['archive_sha256'] and mat.sha(images['F'])==meta['png_sha256']
        assert mat.sha(images['I'])==ALT_SHA
        self.urls={k:'data:image/png;base64,'+base64.b64encode(v).decode('ascii') for k,v in images.items()}
        tok=mat.encoding()
        class Local:
            def tokenize_segment(self,text,*,allow_special):
                return tok.encode(text,allowed_special='all' if allow_special else set(),disallowed_special=())
        self.encoder=mat.Qwen4ChatEncoder(Local())
        self.img=tok.encode_single_token('<|image_pad|>')
        text=raw.decode()
        orig=self.ids(mat.messages(text,'jsonedit','placeholder'),'high')
        assert len(orig)==131072 and mat.sha(','.join(map(str,orig)).encode())==meta['jobs']['jsonedit']['sha256']
        # A purely final image can lie in the uncached remainder of an aligned GDN block.
        # Move it ~5k before the end so we can actually test cache invalidation.
        cut=text.rfind('\n',0,len(text)-13000)
        if cut<=0:cut=len(text)-16000
        self.pre=mat.intro+text[:cut]+'\n</архив>\nИллюстрации к карточке музейного магазина\n'
        self.post='\n<архив>\n'+text[cut:]+'\n</архив>\nШаблон карточки для справки\n'+component+'\n'
        fixed=Case('cold')
        # Retain exact 128K for the cold request. All cases share this whole prefix.
        old=self.post
        n=len(self.ids(self.msg(fixed),'high'))
        delta=131072-n
        if delta>0:
            tokens=tok.encode_ordinary(text[:8192])
            for bump in (0,-1,1,-2,2,-3,3,-4,4):
                added=tok.decode(tokens[:max(0,delta+bump)],errors='ignore')
                self.post=old+added
                if len(self.ids(self.msg(fixed),'high'))==131072:break
        elif delta<0:
            block=tok.encode_ordinary(text[cut:])
            for bump in (0,-1,1,-2,2,-3,3,-4,4):
                tail=tok.decode(block[:len(block)+delta+bump],errors='ignore')
                self.post=old.replace(text[cut:],tail)
                if len(self.ids(self.msg(fixed),'high'))==131072:break
        actual=self.ids(self.msg(fixed),'high')
        assert len(actual)==131072 and 110000<=actual.index(self.img)<127200
    def msg(self,case,wire=False):
        items=[dict(type='text',text=self.pre)]
        items.extend(dict(type='image_url',image_url=dict(url=self.urls[x] if wire else 'placeholder')) for x in case.images)
        items.extend([dict(type='text',text=self.post),dict(type='text',text='\n\nЗадание\n'+case.task)])
        return [dict(role='system',content=mat.system),dict(role='user',content=items)]
    def ids(self,msg,effort):
        plain=self.encoder.render_tokens(msg,reasoning_effort=effort,add_generation_prompt=True)
        return list(chain.from_iterable([x]*1024 if x==self.img else [x] for x in plain))
    def body(self,case,salt):
        req=dict(model='q4-fp8',messages=self.msg(case,True),temperature=0,top_p=1,seed=7,stream=True,
                 stream_options={'include_usage':True},reasoning_effort=case.effort,
                 chat_template_kwargs={'enable_thinking':True},return_token_ids=True,cache_salt=salt)
        assert not any(key in req for key in ('max_tokens','max_completion_tokens','reasoning_budget'))
        return json.dumps(req,ensure_ascii=False,separators=(',',':')).encode()
    def render(self,case):
        start=time.perf_counter()
        values=self.ids(self.msg(case),case.effort)
        elapsed=time.perf_counter()-start
        assert values.count(self.img)==1024*len(case.images)
        return values,elapsed

def match(old,new,image_pad):
    a,b=old
    x,y=new
    if a.salt!=x.salt:return 0
    common=next((i for i,(l,r) in enumerate(zip(b,y)) if l!=r),min(len(b),len(y)))
    if a.images[0]!=x.images[0]:common=min(common,b.index(image_pad),y.index(image_pad))
    return common

if __name__=='__main__':
    data=Data()
    IMAGE_PAD=data.img
    done=[]
    for c in cases(True):
        ids,t=data.render(c)
        bound=max([0]+[match(prev,(c,ids),IMAGE_PAD) for prev in done])
        print(c.label,len(ids),ids.index(data.img),bound,round(t,4))
        done.append((c,ids))
