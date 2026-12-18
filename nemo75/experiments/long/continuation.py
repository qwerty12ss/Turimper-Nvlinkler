"""Bounded causal reuse with long inputs. Start at the original 261632 positions."""
from experiments.long.needle import generate
import hashlib
def evaluate_long(session,save,reserve=512,control=True):
    full=generate(session,here,262144-reserve,.65,garden=True)
    append=full+' Только одно слово.'
    edit=append.replace('растёт барбарис.','растёт ландыш.')
    assert edit!=append
    session.prefix=None
    session.model.reset()
    torch.cuda.empty_cache()
    info={}
    for mode,text,limit,reuse,answer in [
        ('cold',full,reserve,True,'барбарис'),
        ('same',full,reserve,True,'барбарис'),
        ('direct',full,reserve,True,'барбарис'),
        ('extend',append,reserve-16,True,'барбарис'),
        ('edit',edit,reserve-16,True,'ландыш'),
        ('repeat_edit',edit,reserve-16,True,'ландыш'),
        ('fresh_extend',append,reserve-16,False,'барбарис'),
        ('fresh_edit',edit,reserve-16,False,'ландыш')]:
        if not control and mode.startswith('fresh'):continue
        for d in (0,1):torch.cuda.reset_peak_memory_stats(d)
        print('long',mode,time.strftime('%T'),flush=True)
        if mode=='direct':session.decode=Session.decode.__get__(session)
        try:
            row=session.ask(text,limit,reuse=reuse)
        finally:
            if mode=='direct':del session.decode
        row.update(text_digest=hashlib.sha256(text.encode()).hexdigest(),
                   prefill_tps=round((row['input_tokens']-row['cached'])*1000/row['ttft_ms'],2),
                   capacity=[i.limit for i in m.indices.values()],
                   positions=limit+row['input_tokens'],mem=memory_stats(),
                   hits=cache.check(False),correct=answer in row['text'].lower())
        print(mode,row['input_tokens'],row['cached'],row['ttft_ms'],row['prefill_tps'],row['decode_tps'],row['output_tokens'],row['sha256'][:7],row['correct'],[v['free'] for v in row['mem']],flush=True)
        info[mode]=row
        (here/'experiments/long'/(save+'.json')).write_text(json.dumps(info,indent=2,ensure_ascii=False))
        if mode=='same' or mode=='direct':assert row['sha256']==info['cold']['sha256']
        if mode=='direct':split_trials(session,text,limit,info['cold'],'split262')
        if mode=='repeat_edit':assert row['sha256']==info['edit']['sha256']
        if mode in ('extend','edit'):assert 0<row['cached']<row['input_tokens']
        if mode.startswith('fresh'):print('cached suffix agreement',mode,row['sha256']==info[mode[6:]]['sha256'],flush=True)
    cache.check(True)
    return info
