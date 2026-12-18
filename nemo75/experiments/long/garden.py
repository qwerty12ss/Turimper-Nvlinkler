"""Full generation and direct greedy replay with the same prompt state."""
from experiments.long.needle import generate
import hashlib,json,time
from service import Session
def garden(session,here,length,part,save,limit=512,control=True):
    text=generate(session,here,length-limit,part,garden=True)
    report=dict(cap=length,part=part,sha256=hashlib.sha256(text.encode()).hexdigest())
    print('start',save,length,len(text),time.strftime('%T'),flush=True)
    session.prefix=None
    for name in (['cold','warm','direct'] if control else ['cold','warm']):
        if name=='direct':session.decode=Session.decode.__get__(session)
        try:
            r=session.ask(text,limit,reuse=True)
        finally:
            if name=='direct':del session.decode
        r['correct']='барбарис' in r['text'].lower()
        r['prefill_tps']=round(1000*(r['input_tokens']-r['cached'])/r['ttft_ms'],2)
        report[name]=r
        print(name,r['correct'],r['input_tokens'],r['output_tokens'],r['ttft_ms'],r['prefill_tps'],r['decode_tps'],r['sha256'][:7],flush=True)
        (here/'experiments/long'/(save+'.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2))
        assert report['cold']['sha256']==r['sha256']
    return report
