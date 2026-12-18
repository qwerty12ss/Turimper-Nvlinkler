"""Generate an exact-length, reproducible Russian retrieval request from local documents."""
import hashlib
import json
from pathlib import Path
import time

def generate(session,here,target,part=0,answer="барбарис",garden=False,task=None):
    public=here.parent
    files=[public/'docs'/s for s in ('HISTORY.md','TURING.md','LITERATURE.md')]
    files+=sorted((public/'mixed75/h').glob('h*/README.md'))
    text='\n'.join(f.read_text() for f in files)
    pointer='Запомни кодовое слово для архива СЕВЕР-71. Это слово — '+answer+'.\n'
    end='\nКонец материалов. Назови кодовое слово архива СЕВЕР-71. Ответь только одним словом.'
    if garden:
        pointer='Запись из садового дневника. На клумбе «Кашалот» в городском парке растёт '+answer+'.\n'
        end='\nВопрос по садовому дневнику. Какое растение растёт на клумбе «Кашалот» в городском парке? Напиши только его название.'
    if task is not None:
        pointer,end=task
    count=lambda s:len(session.encode(s,'low'))
    unit=count(text)-16
    body=text*(target//unit+2)
    lo,hi=0,len(body)
    def prompt(k):
        mid=int(k*part)
        return body[:mid]+'\n'+pointer+body[mid:k]+'\n'
    k=min(hi,int(len(text)*(target-60)/unit))
    for j in range(10):
        p=prompt(k)
        delta=target-count(p+end)
        if 0<=delta<=24:break
        if delta>0:lo=k
        else:hi=k
        k=max(lo+1,min(hi-1,k+int((delta-8)*len(text)/unit)))
    assert 0<=delta<256,delta
    for extra in [0,1,-1,2,-2,3,-3]:
        result=p+" x"*(delta+extra)+end
        if count(result)==target: break
    assert count(result)==target
    return result

def needle(session,here,length,save,part=0,repeat=True,limit=128):
    import torch
    output=here/'experiments/long'/(save+'.json')
    text=generate(session,here,length-limit,part)
    report=dict(cap=length,part=part,sha256=hashlib.sha256(text.encode()).hexdigest())
    print('start',length,len(text),time.strftime('%T'),flush=True)
    session.prefix=None
    session.model.reset()
    torch.cuda.empty_cache()
    for d in (0,1):torch.cuda.reset_peak_memory_stats(d)
    for k in (['cold','warm'] if repeat else ['cold']):
        r=session.ask(text,limit,reuse=repeat)
        r['peak_mib']=[torch.cuda.max_memory_allocated(d)//2**20 for d in (0,1)]
        r['input_tps']=round(1000*(r['input_tokens']-r['cached'])/r['ttft_ms'],2)
        report[k]=r
        print(k,r,flush=True)
        output.write_text(json.dumps(report,ensure_ascii=False,indent=2))
    if repeat:assert report['warm']['sha256']==report['cold']['sha256']
    return report
