"""One independent holdout run, same prefix, no selection from these measurements."""
from m2report import load,median
from diagnose import save,F,raw,kl
from src.policy20 import choose
import csv,statistics as st,math,states
def report():
    summary=[];samples=[];checks=[];digest=[]
    for k in (128,256,512):
        seq=load(f'fixedwarmk{k}m18171')
        cold=load(f'fixedcoldk{k}m18171')
        if not seq:continue
        assert len(seq)==32 and len(cold)==3 and not cold[0]['cached'] and cold[1]['cached']==seq[0]['cached']
        n=1024*k-seq[0]['cached']
        assert len(set((x['id_hash'],x['text_hash']) for x in seq+cold))==1
        assert all(r['cached']==1024*k-n and r['prompt_ids_equal'] and r['cache_safe'] and r['stopped'] and not r['preemptions'] and r['answer_ok'] for r in seq)
        a,b=[[r for r in seq if r['pp20_request']==i] for i in [0,18171]]
        assert len(a)==len(b)==16
        for r in seq:
            samples.append({key:r[key] for key in ['tag','pp20_request','cached','prompt','prefill_s','queue_s','server_render_s','server_ttft_s','ttft_s','visible_s','wall_s','client_json_s','decode_tps','accepted_pct','window_ms','id_hash','text_hash']})
        s=dict(size_k=k,path=choose(n),remaining=n,cached=1024*k-n,pairs=16,cold_s=cold[0]['prefill_s'],cold_ttft_s=cold[0]['ttft_s'],cold_visible_s=cold[0]['visible_s'],cold_wall_s=cold[0]['wall_s'])
        for col in ['ttft_s','server_ttft_s','prefill_s','server_render_s','queue_s','visible_s','wall_s']:
            name=col[:-2]+'_ms'
            x,y=[median(z,col) for z in [a,b]]
            s['old_'+name],s['new_'+name],s['delta_'+name]=x,y,round(y-x,4)
        for label,z in [('old',a),('new',b)]:
            for field in ('decode_tps','accepted_pct','window_ms'):
                s[label+'_'+field]=round(st.median(r[field] for r in z),5)
            s[label+'_min_ms']=round(1000*min(r['ttft_s'] for r in z),3)
            s[label+'_max_ms']=round(1000*max(r['ttft_s'] for r in z),3)
        blocks=[]
        for i in range(0,len(seq),4):
            q=seq[i:i+4]
            assert [r['pp20_request'] for r in q] in ([0,18171,18171,0],[18171,0,0,18171])
            blocks.append(median([r for r in q if r['pp20_request']],'ttft_s')-median([r for r in q if not r['pp20_request']],'ttft_s'))
        s['median_block_delta_ms']=round(st.median(blocks),4)
        s['wins']=sum(x<0 for x in blocks)
        s['mean_block_delta_ms']=round(st.mean(blocks),4)
        s['paired_half_width_95_ms']=round(2.364625*st.stdev(blocks)/math.sqrt(8),4)
        summary.append(s)
        print(k,choose(n),round(s['cold_s'],4),s['old_ttft_ms'],s['new_ttft_ms'],s['delta_ttft_ms'],'paired',s['mean_block_delta_ms'],s['paired_half_width_95_ms'],'wins',s['wins'])
        end=load(f'fixedtailk{k}m18171')
        if not end:continue
        old=load(f'finalk{k}m0')[1]['tag']
        new=end[0]['tag']
        v=kl.compare(old,new)
        assert v['n']==v['m']==v['common']==v['positions']==v['same_bits'] and not v['bad_argmax'] and not v['max']
        checks.append(v)
        def read(tag,r):
            d=states.read(raw/tag/f'states{r}.jsonl')
            assert d[-1]['done'] and not any('error' in b for b in d)
            return [(x['key'],x['sha'],x['shape'],x['dtype'],x['size']) for x in d if 'key' in x]
        for rank in [0,1]:
            x=read(old,rank)
            assert x==read(new,rank)
            digest.append(dict(size_k=k,rank=rank,h17=old,policy=new,fields=len(x),bytes_hashed=sum(item[-1] for item in x),errors=0))
    for label,rows in [('confirmed',summary),('heldout',samples),('confirmed_vocab',checks),('confirmed_state',digest)]:
        save(F/f'data/{label}.csv',rows)
if __name__=='__main__':report()
