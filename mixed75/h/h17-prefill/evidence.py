"""Reconstruct the numerical control from archived runs. No prompts or labels exported."""
import os,json,csv,subprocess,re,hashlib
from pathlib import Path
assert __debug__
E=Path(os.environ['E']);B=Path(os.environ['B']);X=Path(os.environ['X'])
H=E/'mixed75/h'
def read(p):
    with open(p) as f:return list(csv.DictReader(f))
def export(p,records):
    with open(p,'w') as f:
        out=csv.DictWriter(f,fieldnames=records[0],lineterminator='\n')
        out.writeheader();out.writerows(records)
data=H/'h15/data'
results=E.parent/'reports/H17-draft/results'
keep='k tag local_count images image_tokens engine_cached prefix_hits prefix_queries mm_hits mm_queries prefill_s ttft_s visible_s wall_s decode_tps accepted_pct window_ms windows generated answer_ok stopped cache_safe'.split()
cold=[]
for size in [128,256,512]:
    rows=list(map(json.loads,(results/f'cold{size}/results.jsonl').read_text().splitlines()))
    assert [r['phase'] for r in rows]==['live3','live3','live0','live3']
    assert len({r['id_hash'] for r in rows})==len({r['text_hash'] for r in rows})==1
    for r in [rows[0],rows[1],rows[3]]:
        assert r['answer_ok'] and r['cache_safe'] and r['stopped'] and r['image_tokens']==1024
        cold.append({k:r[k] for k in keep})
export('baseline.csv',cold)
for name in ['timeline','kernels']:
    export('prior_'+name+'.csv',[r for r in read(data/(name+'.csv')) if re.fullmatch('links14cold(128|256|512)-000-fox-10',r['tag']) and (name=='timeline' or r['phase']=='prepared-last_chunk')])
export('prior_hw.csv',[r for r in read(data/'hardware_median.csv') if r['run']=='cold512'])
stats=read(H/'h5/results/qsa_ncu.csv')
for rec in stats:
    if rec['method']!='reuse':continue
    f=Path(os.environ['Q']).parent/('reuse-tp'+rec['rank']+'.csv')
    lines=f.read_text().splitlines();i=next(j for j,x in enumerate(lines) if x.startswith('"ID","Process'))
    rec['l2_hit']=list(csv.DictReader(lines[i:]))[-1]['lts__t_sector_hit_rate.pct']
export('prior_ncu.csv',[r for r in stats if r['method']=='reuse'])
def sass(f):
    for text in subprocess.check_output(['cuobjdump','-sass',str(f)],text=True).split('Function : ')[1:]:
        sym=text.splitlines()[0].strip()
        if 'qsa_sparse_paged_gqa_splitk_wmma_kernel' in sym:sym=sym[sym.index('qsa_sparse_paged_gqa_splitk_wmma_kernel'):]
        words=re.findall(r'/\* (0x[0-9a-f]{16}) \*/',text)
        if not words:continue
        row=dict(file=f.name,name=sym,instructions=len(words)//2,sha256=hashlib.sha256(''.join(words).encode()).hexdigest())
        for op in ['FFMA','FMUL','SHFL','HMMA','LDSM','BAR','LDG','STG','LDS','STS','LDL','STL']:
            row[op]=len(re.findall(r'\b'+op+r'\b',text))
        yield row
files=[B/'candidate/pp17_scan.so',B/'candidate/pp17_index.so',B/'stages.so',X/'qsa14_01.so',B/'ref.so',X/'.build/site/vllm/models/qwen4_exp/nvidia/ops/qwen4_sm75_qsa_paged.so']
records=[r for f in files for r in sass(f)]
export('sass.csv',records)
print('A matched',len([r for r in records if r['sha256'].startswith('075c2306d525')]))
for r in records:
    if r['file'].startswith('pp17') and ('scan4608' in r['name'] or 'scores' in r['name']):
        print(r['name'][:42],r['instructions'],r['FFMA'],r['SHFL'],r['HMMA'],r['LDSM'])
