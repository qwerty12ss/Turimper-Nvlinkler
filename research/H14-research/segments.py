"""Replay the checkpoint's Python encoder without a serving process."""
import csv,os,time,statistics as st,sys,ast,copy,json
from pathlib import Path
src=Path(__file__).resolve().parent
sys.path.insert(0,str(src.parent/'H13-accept'))
from cases import I,Case,data_at,jobs
from segment14 import SegmentCache
from tables import save
rows=[]
for k in [128,256,512]:
    d=data_at(k)
    ref=d.encoder
    cached=SegmentCache(ref.tok)
    enc=I.mat.Qwen4ChatEncoder(cached)
    def run(e,msg,effort):
        # Equivalent to the native apply_chat_template tokenize=True, no truncation.
        t=time.perf_counter()
        x=e.render_tokens(msg,reasoning_effort=effort,add_generation_prompt=True)
        return x, (time.perf_counter()-t)*1e3
    for i,job in enumerate(['fox','fields','text','fox','fields','text','fox','fields','text','fox','fields','text','fox','fox','fox','fox','fox','fox','fox','fox']):
        images='IF' if i in (12,13) else 'F'
        effort='low' if i==13 else 'high'
        c=Case(job,images,jobs[job],effort)
        # Match the APC validation workload with a fresh request object on every call.
        m=d.msg(c)
        part=m[1]['content'][0]
        if i in (14,15):
            off=len(part['text'])//2
            part['text']=part['text'][:off]+'й\u0301🦊<|im_end|>\r\n'+part['text'][off:]
        if i==16:part['text']+=' appended suffix'
        salt=None if i==19 else ('other' if i>=17 else 'common')
        r1=json.loads(json.dumps(m,ensure_ascii=False))
        r2=json.loads(json.dumps(m,ensure_ascii=False))
        cached.begin(salt)
        if i%2==0:
            a,base=run(ref,r1,effort);b,new=run(enc,r2,effort)
        else:
            b,new=run(enc,r2,effort);a,base=run(ref,r1,effort)
        assert a==b,(k,i)
        if i in (0,17,19):assert cached.hits==0
        if i<12:
            expected=d.render(c)[0] if i<3 else None
            if expected:assert len(expected)==len(a)+1023
        rows.append(dict(k=k,trial=i,task=job,images=len(images),effort=effort,ids=len(a),scope_reset=i in (0,17,19),hit=cached.hits,miss=cached.misses,reused=cached.covered,bytes=cached.size,base_ms=round(base,4),new_ms=round(new,4),exact=True))
    save(src/'tokenizer.csv',rows)
    sub=[r for r in rows if r['k']==k and 1<=r['trial']<12]
    print('segment',k,len(sub),*[round(st.median(r[z] for r in sub),3) for z in ('ids','reused','base_ms','new_ms','bytes')],flush=True)
