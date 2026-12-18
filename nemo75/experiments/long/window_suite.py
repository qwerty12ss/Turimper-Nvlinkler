from experiments.long.draft_window import evaluate_window
from experiments.long.variety import context_question
def run_window_experiments(session):
    options=[(0,0),(512,32),(1024,64),(1536,64),(4096,128),(8192,128),(16384,256)]
    r=evaluate_window(session,here,'window_garden',options,series_limit['fresh_edit']['sha256'],limit=496,trials=2)
    for i,part in ((0,.02),(3,.45)):
        text,_=context_question(session,here,261376,i,part)
        session.prefix=None
        m.place(m.prefetch_profile)
        target=session.ask(text,768,reuse=True)
        old=json.loads((here/'experiments/long/assorted.json').read_text())
        ref=next(x['direct']['sha256'] for x in old if x['id']==i and x['length']==262144)
        assert target['sha256']==ref
        print('window prefill',i,target['ttft_ms'],target['decode_tps'],flush=True)
        evaluate_window(session,here,'window'+str(i),options,ref,limit=768)
    cache.check(True)
run_window_experiments(session)
