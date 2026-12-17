from nextcpu import *
import os,gzip
os.environ['TIKTOKEN_CACHE_DIR']=''
os.environ['HF_HUB_OFFLINE']='1'
PERF=DIR.parents[3]/'qwen4-35b-sm75-tp2-20261204/performance'
REF=PERF/'weicj-fp8-repeat-tp2-20261211'
BASE=PERF/'weicj-fp8-night-tp2-20261211'
DATA=PERF/'tp2-long-1213'/'data'
sys.path[:0]=[str(REF),str(DATA.parent)]
import materials as mat
import studio
from tasks import extra
studio.install(mat.tasks);mat.tasks.update(extra)
tok=mat.encoding()
class Tok:
    def tokenize_segment(self,text,*,allow_special):return tok.encode(text,allowed_special='all' if allow_special else set(),disallowed_special=())
chat=mat.Qwen4ChatEncoder(Tok())
image=tok.encode_single_token('<|image_pad|>')
archives={'seo':(BASE,'128'),'scene':(REF,'256.scene'),'jsonedit':(DATA,'128.jsonedit'),'guide':(REF,'512.guide')}
def input_tokens(tag):
    root,stem=archives[tag]
    raw=gzip.decompress((root/(stem+'.txt.gz')).read_bytes())
    meta=json.loads((root/(stem+'.input.json')).read_text())
    assert mat.sha(raw)==meta['archive_sha256']
    vals=chat.render_tokens(mat.messages(raw.decode(),tag,'placeholder'),reasoning_effort='high',add_generation_prompt=True)
    i=vals.index(image);assert vals.count(image)==1
    vals=vals[:i]+[image]*1024+vals[i+1:]
    assert mat.sha(','.join(map(str,vals)).encode())==meta['jobs'][tag]['sha256'],tag
    return np.asarray(vals,np.int32)
if __name__=='__main__':
    for name in ('seo','scene'):
        prompt=input_tokens(name)
        print(name,len(prompt))
