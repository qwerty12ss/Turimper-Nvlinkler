"""Replay public benchmark task archives locally. Never exports text, IDs, embeddings or hashes."""
import os,sys,hashlib,csv,json,gzip
from pathlib import Path
import numpy as np
p=Path(os.environ["PERF"]).resolve()
s=Path(os.environ["H9"]).resolve()/"src"
suite=p/'tp2-long-1213'
sys.path[:0]=[str(suite),str(p/'weicj-fp8-repeat-tp2-20261211')]
from tasks import extra
from materials import tasks,encoding,Qwen4ChatEncoder,sha,messages
from studio import install
install(tasks)
tasks.update(extra)
enc=encoding()
class Tok:
    def tokenize_segment(self,text,*,allow_special):
        return enc.encode(text,allowed_special='all' if allow_special else set(),disallowed_special=())
chat=Qwen4ChatEncoder(Tok())
img=enc.encode_single_token('<|image_pad|>')
def ids(text,task):
    out=chat.render_tokens(messages(text,task,'placeholder'),reasoning_effort='high',add_generation_prompt=True)
    i=out.index(img)
    assert out.count(img)==1
    return out[:i]+[img]*1024+out[i+1:]
vocab={hashlib.sha256(str(i).encode()).digest()[:16]:i for i in range(248320)}
assert len(vocab)==248320
maps=[list(map(int,np.fromfile(s/f'map{i}.bin',dtype='<i4')+i*124160)) for i in [0,1]]
allowed=set(maps[0]+maps[1])
assert allowed==set(range(98304))|set(range(124160+23296,248320))
def select(prompt,cap=24576,history=16384,bonus=()):
    st=set();recentn=[];fifo=[]
    for order in maps:
        core=order[:cap-4096];rest=order[cap-4096:]
        other=set(rest)
        recent=list(dict.fromkeys(t for t in reversed(prompt[-history:]) if t in other))[:4096]
        rset=set(recent)
        extra=[t for t in bonus if t in other and t not in rset]
        chosen=(recent+extra)[:4096]
        rset=set(chosen)
        tail=chosen+[t for t in rest if t not in rset][:4096-len(chosen)]
        fifo.append(tail[-512:][::-1])
        st.update(core+tail)
        recentn.append(len(recent))
    assert len(st)==cap*2
    return st,fifo,recentn
def replay(prompt,out,cap,history,bonus=()):
    guaranteed=set(maps[0][:cap-4096]+maps[1][:cap-4096])
    st,fifo,recentn=select(prompt,cap,history,bonus)
    base=set(maps[0][:cap]+maps[1][:cap])
    untouched=st.copy()
    cold=basecold=outside=hit_again=0
    misses=[0,0]
    for j,t in enumerate(out):
        cold+=t not in untouched
        basecold+=t not in base
        if t not in allowed:outside+=1;continue
        if t in st:
            hit_again+=t not in untouched
            continue
        r=t//124160
        ix=misses[r]%512;misses[r]+=1
        st.remove(fifo[r][ix]);fifo[r][ix]=t;st.add(t)
    return dict(cap_per_rank=cap,history=history,static_missing=basecold,initial_missing=cold,
                distinct_initial_missing=len(set(out)-untouched),non_draftable=outside,
                rank0_recent=recentn[0],rank1_recent=recentn[1],
                promotions_r0=misses[0],promotions_r1=misses[1],reused_after_promotion=hit_again,
                core_coverage_pct=round(100*(1-sum(t not in guaranteed for t in out)/len(out)),4))
# Probe a causal deterministic suffix candidate at EVERY output position. Candidate tokens
# have to be in the history before the query, even when a repeated string overlaps itself.
def probe(prompt,out,nmin,history):
    seq=prompt[-history:] if history else []
    # store last endpoint of each prefix. Truncated prompt + generated text only.
    upto=12
    idx={}
    def append(token):
        for n in range(nmin,min(len(seq),upto)+1):
            idx[tuple(seq[-n:])]=len(seq)
        seq.append(token)
    buf=seq;seq=[]
    for t in buf:append(t)
    hist=np.zeros(8,int)
    offered=sent=0
    j=1; steps=full=0
    for pos,t in enumerate(out):
        ix=None
        for n in range(min(len(seq),upto),nmin-1,-1):
            ix=idx.get(tuple(seq[-n:]))
            if ix is not None:break
        hits=0
        if ix is not None:
            cand=seq[ix:ix+7]
            offered+=1;sent+=len(cand)
            for x,y in zip(cand,out[pos:pos+7]):
                if x!=y:break
                hits+=1
        # No H9 tree here. One first token from prefill. Last window is clipped.
        if pos==j:
            steps+=1
            j+=hits+1
            full+=int(hits==7)
        hist[hits]+=1
        append(t)
    assert hist.sum()==len(out)
    assert len(out)<=j<=len(out)+1
    return dict(suffix_only_steps=steps,suffix_only_7=full,required_ms_at_parity=round(1000*bench["decode_s"]/steps,5),suffix_min=nmin,suffix_max=upto,prompt_tail=history,offered=offered,proposed=sent,
                first_correct=sum(hist[1:]),ge3=sum(hist[3:]),ge5=sum(hist[5:]),full7=hist[7],
                mean_prefix_all=round(np.dot(hist,np.arange(8))/len(out),5))
def save(name,rows):
    with open(name,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
counts=[];suffix=[];jobs=[]
for k,t in [(128,'jsonedit'),(256,'diffedit'),(512,'jsonedit')]+[(k,t) for k in (128,256,512) for t in ('guide','art' if k==128 else 'print')]:
    core=t in extra
    case='guide' if t=='guide' else 'extras'
    folder=(p/'tp2-H9-lab-1215/results/coldbest'/f'{k}-core-L') if core else (p/'tp2-H7-lab-1215/results/cold'/f'{k}-{case}-L')
    bench=json.loads((folder/f'{t}.json').read_text())
    src=(suite/'data') if core else (p/'weicj-fp8-night-tp2-20261211') if t=='art' else (p/'tp2-H6-lab-1215/inputs') if k==128 else (p/'weicj-fp8-repeat-tp2-20261211')
    prompt=ids(gzip.decompress((src/f'{k}.{t}.txt.gz').read_bytes()).decode(),t)
    assert len(prompt)==1024*k and sha(','.join(map(str,prompt)).encode())==bench['input_sha256']
    raw=(folder/f'{t}.hashes').read_bytes()
    if core:assert raw==(p/'tp2-H9-lab-1215/results/auditbest'/f'{k}-core-L'/f'{t}.hashes').read_bytes()
    out=[vocab[raw[i:i+16]] for i in range(0,len(raw),16)]
    assert len(out)==bench['generated']
    common=dict(k=k,task=t,n=len(out),unique=len(set(out)),ref="H9" if core else "H7L",K7_steps=int(bench["windows"]),K7_ms=round(1000*bench["decode_s"]/bench["windows"],5))
    jobs.append((common,prompt[-65536:],out))
    for cap in (16384,20480,24576,28672):
        for tail in (16384,65536) if cap==24576 else (16384,):
            row=dict(**common,**replay(prompt,out,cap,tail))
            counts.append(row)
            if cap==24576 and tail==16384:print(k,t,row['initial_missing'],flush=True)
    for nmin in (2,4,8):
        for tail in (0,16384):suffix.append(dict(**common,**probe(prompt,out,nmin,tail)))
save('vocab.csv',counts);save('suffix.csv',suffix)

# Diagnostic only. Do not retain ID tables or fine-tune on the benchmark.
# Use frequency of output IDs outside the fixed core on the second rank.
from collections import Counter
def family(c):return "editing" if c['task'] in ('jsonedit','diffedit') else c['task']
pool=set(maps[1][20480:])
cv=[]
for c,prompt,out in jobs:
    label=family(c)
    train=Counter(t for b,_,seq in jobs if family(b)!=label for t in seq if t in pool)
    top=sorted(train,key=lambda t:(-train[t],t))
    for n in [0,64,256,512,1024]:
        result=replay(prompt,out,24576,16384,top[:n])
        cv.append(dict(**c,holdout=label,rank1_budget=n,training_unique=len(train),**result))
save('vocab_holdout.csv',cv)
