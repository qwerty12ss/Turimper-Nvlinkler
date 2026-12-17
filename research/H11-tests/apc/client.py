"""Private 18753 APC client. Aggregate metrics only. No weights, engine or switch writes."""
import argparse, csv, io, json, os, re, secrets, sys, time
from pathlib import Path
import requests
from inputs import DIR,ENG,Data,cases,match
BASE='http://127.0.0.1:18753'
F0_ENGINE=ENG.parent/'tp2-H11-H11F-engine-1216'
clock=time.monotonic
os.umask(0o077)

class Problem(Exception):pass

def require(cond,code):
    if not cond: raise Problem(code)
def read(file):
    return (ENG/file).read_text().strip()
def flags():
    require(Path.cwd().resolve()==ENG and not (ENG/'STOP').exists(),'wrong_or_stopped_lab')
    if ENG==F0_ENGINE:
        require(read('far11.mode')=='0','need_far11_mode_0')
        require(not os.path.lexists(ENG/'rank11.f16'),'need_original_rank11')
    require(read('draft_mode')=='3' and read('draft_diag')=='0','need_draft_stage3_diag0')
    require(read('which6')=='B' and read('state/mode')=='B','need_B')
    require(not read('audit_path') and read('ceiling')=='32','need_no_audit_ceiling32')
    cfg=json.loads(read('active7.json'))
    require(cfg['mode']=='L' and not cfg.get('audit') and not cfg.get('meter'),'need_L_audit_off_meter_off')
    loc=Path(cfg['path']).resolve()
    require(loc.is_dir() and loc.is_relative_to('/dev/shm'),'need_existing_active7_path_in_dev_shm')
    return (ENG/'engine.log').stat().st_size

def peek(offset):
    with open(ENG/'engine.log','rb') as f:
        f.seek(offset)
        return re.sub(r'\x1b\[[0-9;]*m','',f.read().decode(errors='replace'))

def memory():
    lines=peek(0)
    kv=re.findall('GPU KV cache size: ([0-9,]+) tokens',lines)
    size=int(kv[-1].replace(',','')) if kv else None
    require('Application startup complete' in lines,'not_ready')
    require(size is None or size>135168,'insufficient_kv_capacity')
    return size

def verify(pos):
    deadline=clock()+1.3
    while True:
        lines=peek(pos)
        f=re.findall(r'SM75 H finished.*?chunks (\d+) graphs (\d+) wide (\d+) branched (\d+) mismatch (\d+)',lines)
        if f or clock()>deadline: break
        time.sleep(.10)
    r=dict(graph_B=lines.count('H6 graph selected B')>=2,
           draft_stage3=lines.count('H10 draft stage 3 diag 0 fit 89dc8bfe0aef4b19')>=2,
           qsa_B=sum('H10 QSA setup' in x and 'B-original' in x for x in lines.splitlines())>=2,
           arm_L=lines.count('H7 active L')>=2)
    if f:
        r.update(zip(['chunks','graph_steps','recorded_windows','branched','mismatch'],map(int,f[-1])))
    r['flags_verified']=all(r.get(k) for k in ('graph_B','draft_stage3','qsa_B','arm_L')) and r.get('mismatch')==0
    return r

histos=('request_prefill_time','request_decode_time','request_inference_time','request_queue_time',
        'request_render_duration','time_to_first_token','e2e_request_latency')
counters=('spec_decode_num_drafts','spec_decode_num_accepted_tokens','spec_decode_num_draft_tokens',
          'prefix_cache_hits','prefix_cache_queries','prompt_tokens','prompt_tokens_cached',
          'mm_cache_queries','mm_cache_hits','num_preemptions','generation_tokens','request_success')
names={'num_requests_running','num_requests_waiting','kv_cache_usage_perc'}|{x+'_seconds_'+s for x in histos for s in ('sum','count')}|{x+'_total' for x in counters}
def parse(raw):
    vals={}
    for k,labels,v in re.findall(r'(?m)^vllm:(\w+)(?:\{([^\n]*?)\})? ([^\s]+)',raw):
        if k not in names:continue
        if k=='request_success_total':
            match=re.search(r'finished_reason="([^"]+)"',labels)
            if match:
                key='finished_'+match.group(1).lower()
                vals[key]=vals.get(key,0.)+float(v)
        vals[k]=vals.get(k,0.)+float(v)
    return vals
def metrics(session):
    with session.get(BASE+'/metrics',timeout=(5,15),allow_redirects=False) as res:
        require(res.status_code==200,'metrics_http_'+str(res.status_code))
        v=parse(res.text)
        require('num_requests_running' in v and 'num_requests_waiting' in v,'metrics_required')
        return v
def busy(m):return m['num_requests_running']+m['num_requests_waiting']
def complete(session,before,cancel):
    deadline=clock()+15
    while True:
        a=metrics(session)
        delta={k:v-before.get(k,0) for k,v in a.items()}
        count=delta.get('request_prefill_time_seconds_count',0)
        if busy(a)==0 and (count>=1 or (cancel and delta.get('request_success_total',0))):
            require(count<=1 and delta.get('request_success_total',0)<=1,'concurrent_requests')
            return a,delta
        if clock()>deadline:
            require(not busy(a),'not_quiescent')
            if cancel:return a,delta
            raise Problem('missing_finished_metrics')
        time.sleep(.1)
def duration(d,key):
    return d.get(key+'_seconds_sum') if d.get(key+'_seconds_count')==1 else None
def check_answer(text,case):
    s=re.sub(r'[^а-яёa-z0-9]','',text.lower())
    return s=='1337' if case.images[-1]=='I' else s in {'лиса','лис','лисица','лисёнок','лисенок','лисичка','fox'}
def common_metrics(delta):
    def get(x):return delta.get(x+'_total')
    w=get('spec_decode_num_drafts')
    draft=get('spec_decode_num_draft_tokens')
    acc=get('spec_decode_num_accepted_tokens')
    dt=duration(delta,'request_decode_time')
    return dict(prefill_s=duration(delta,'request_prefill_time'),queue_s=duration(delta,'request_queue_time'),
                server_ttft_s=duration(delta,'time_to_first_token'),server_render_s=duration(delta,'request_render_duration'),
                decode_s=dt,engine_inference_s=duration(delta,'request_inference_time'),server_e2e_s=duration(delta,'e2e_request_latency'),
                prefix_hits=get('prefix_cache_hits'),prefix_queries=get('prefix_cache_queries'),
                mm_hits=get('mm_cache_hits'),mm_queries=get('mm_cache_queries'),preemptions=get('num_preemptions'),
                windows=w,accepted=acc,drafted=draft,accepted_pct=100*acc/draft if draft and acc is not None else None,
                window_ms=1000*dt/w if dt and w else None,engine_prompt=get('prompt_tokens'),
                engine_cached=get('prompt_tokens_cached'),engine_generated=get('generation_tokens'))

def run_case(session,data,c,salt,prior,seen):
    ids,local_s=data.render(c)
    bound=max([0]+[match(prev,(c,ids),data.img) for prev in prior])
    then=clock()
    body=data.body(c,salt)
    build=clock()-then
    pos=flags()
    before=metrics(session)
    require(not busy(before),'busy_lab')
    start=clock()
    token_t=visible=first_sse=finish=usage=prompt=None
    tokens=[]
    answer=[]
    aborted=False
    nfirst=0
    with session.post(BASE+'/v1/chat/completions',data=body,headers={'Content-Type':'application/json'},
                      stream=True,timeout=(15,None),allow_redirects=False) as resp:
        headers=clock()-start
        require(resp.status_code==200,'chat_http_'+str(resp.status_code))
        for line in resp.iter_lines(chunk_size=65536):
            if not line.startswith(b'data:'): continue
            if line[5:].strip()==b'[DONE]':break
            now=clock()-start
            if first_sse is None:first_sse=now
            row=json.loads(line[5:])
            require(not row.get('error'),'chat_stream_error')
            if row.get('usage'):usage=row['usage']
            if row.get('prompt_token_ids'):prompt=row['prompt_token_ids']
            for ch in row.get('choices') or []:
                emitted=ch.get('token_ids') or []
                if emitted:
                    if token_t is None:token_t=now;nfirst=len(emitted)
                    tokens.extend(emitted)
                text=(ch.get('delta') or {}).get('content')
                if text:
                    if visible is None:visible=now
                    answer.append(text)
                if ch.get('finish_reason'):finish=ch['finish_reason']
            if c.cancel and tokens and not finish:
                aborted=True
                break
    wall=clock()-start
    after,d=complete(session,before,c.cancel)
    wait=clock()-start-wall
    nums=common_metrics(d)
    row=dict(case=c.label,effort=c.effort,images=len(c.images),same_client=c.salt==0,
             local_count=len(ids),image_start=ids.index(data.img),safe_prefix_upper=bound,
             prompt_ids_equal=prompt==ids if prompt is not None else None,
             local_tokenize_s=local_s,client_json_s=build,headers_s=headers,first_sse_s=first_sse,
             ttft_s=token_t,first_batch=nfirst,visible_s=visible,wall_s=wall,metrics_wait_s=wait,
             kv_before=before.get('kv_cache_usage_perc'),kv_after=after.get('kv_cache_usage_perc'),
             **nums,**verify(pos))
    row['ttft_minus_prefill_s']=token_t-nums['prefill_s'] if token_t and nums['prefill_s'] else None
    row['cancel_requested']=c.cancel
    row['abort_observed']=bool(d.get('finished_abort',0)) if c.cancel else None
    row['received']=len(tokens)
    row['closed_early']=aborted
    if not aborted:
        require(usage and token_t is not None,'missing_stream_usage')
        detail=usage.get('prompt_tokens_details') or {}
        cached=detail.get('cached_tokens')
        n=usage['prompt_tokens']
        mm=(detail.get('multimodal_tokens') or {}).get('image')
        require(cached is not None and 0<=cached<=n,'cached_usage_invalid')
        txt=''.join(answer)
        ref=seen.get((c.images,c.task,c.effort))
        pp,dt=nums['prefill_s'],nums['decode_s']
        row.update(prompt=n,generated=usage['completion_tokens'],image_tokens=mm,cached=cached,
                   cached_pct=100*cached/n,created_cache=detail.get('created_cache_tokens'),
                   uncached=n-cached,prefill_uncached_tps=(n-cached)/pp if pp else None,
                   decode_tps=(len(tokens)-1)/dt if dt else None,
                   reasoning=(usage.get('completion_tokens_details') or {}).get('reasoning_tokens'),
                   stopped=finish=='stop',answer_ok=check_answer(txt,c),
                   answer_matches_first=txt==ref[1] if ref else None,
                   all_output_ids_match_first=tokens==ref[0] if ref else None,
                   same_reference=ref[2] if ref else None,
                   usage_ok=n==len(ids) and mm==1024*len(c.images) and usage['completion_tokens']==len(tokens),
                   cache_safe=cached<=bound and row['prompt_ids_equal'] is True,
                   hit_expected=bound>=65536,hit_observed=cached>0,
                   isolation_ok=cached==0 if c.label in ('cold','low','isolated') else None)
        seen.setdefault((c.images,c.task,c.effort),(tokens,txt,c.label))
        prior.append((c,prompt if prompt is not None else ids))
    return row

def store(out,rows,attrs):
    payload=dict(**attrs,rows=rows)
    for name in ['metrics.json','metrics.csv']:
        f=out/(name+'.tmp')
        if name.endswith('.json'):
            f.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        else:
            with f.open('w') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
                writer.writeheader()
                writer.writerows(rows)
        f.replace(out/name)
def main():
    global ENG
    parser=argparse.ArgumentParser()
    parser.add_argument('--no-cancel',action='store_true')
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--f0',action='store_true',help='Only H11F with far11.mode=0 and no rank11.f16')
    args=parser.parse_args()
    if args.f0:ENG=F0_ENGINE
    data=Data()
    seq=cases(not args.no_cancel)
    if args.dry_run:
        history=[]
        for c in seq:
            ids,elapsed=data.render(c)
            limit=max([0]+[match(prev,(c,ids),data.img) for prev in history])
            print(c.label,len(ids),ids.index(data.img),limit,round(elapsed,4),flush=True)
            data.body(c,'cpu-check')
            history.append((c,ids))
        return
    flags()
    capacity=memory()
    out=DIR/(('run-F0-' if args.f0 else 'run-')+time.strftime('%Y%m%d-%H%M%S'))
    out.mkdir(mode=0o700)
    print('APC recipient 18753; results',out,'capacity',capacity,flush=True)
    state=dict(gpu_kv_tokens=capacity,context=128*1024,stage=3,arm='L',mode='B',no_response_cap=True,
               planned=len(seq),complete=False)
    rows=[]
    salts=[secrets.token_hex(24) for _ in range(2)]
    prior=[]
    seen={}
    with requests.Session() as s:
        s.trust_env=False
        s.headers['Authorization']='Bearer '+read('state/key')
        for c in seq:
            print('APC start',c.label,flush=True)
            row=run_case(s,data,c,salts[c.salt],prior,seen)
            rows.append(row)
            state['complete']=len(rows)==len(seq)
            store(out,rows,state)
            print('APC end',c.label,'cached',row.get('cached'),'ttft',row.get('ttft_s'),'pp',row.get('prefill_s'),
                  'answer_ok',row.get('answer_ok'),'abort',row.get('abort_observed'),
                  'same_ids',row.get('all_output_ids_match_first'),'safe',row.get('cache_safe'),
                  'flags',row.get('flags_verified'),flush=True)
            require(not row.get('preemptions'),'preemptions')
            require(row.get('mismatch',0)==0,'graph_mismatch')
            require(row.get('isolation_ok') is not False,'unexpected_cache_across_salt_or_effort')
            if row.get('prompt_ids_equal') and row.get('cache_safe') is False:
                raise Problem('unsafe_cached_length')
    print('APC finished',len(rows),flush=True)
if __name__=='__main__':
    try:main()
    except Exception as exc:
        # Never print an upstream exception with a request body or credential.
        print('APC error',str(exc) if isinstance(exc,Problem) else type(exc).__name__,flush=True)
        sys.exit(2)
