"""One image after the other two context lengths displaced the prior 128k request."""
import os,hashlib,struct,json,time
from cases import C,E,H,raw,Case,Keep,jobs,write_run
from tables import save,read
def probe(s,data):
    references={v['case']:v for v in read('final128') if v['phase']=='clean' and v['mode']==0}
    salt=(H/'salt128').read_text()
    out=(H/'apc/evicted')
    out.mkdir()
    prior=[];seen=Keep();results=[]
    flag=E/'.apc13-current'
    for job in ['text','fox']:
        tag='evicted-'+job
        folder=out/tag;folder.mkdir()
        scratch=raw/tag;scratch.mkdir()
        write_run(4,128,'time',scratch)
        with flag.open('x') as f:f.write(str(folder))
        try:r=C.run_case(s,data,Case(job,'F',jobs[job]),salt,prior,seen)
        finally:os.unlink(flag)
        ids,txt,_=seen.last
        sha=hashlib.sha256(struct.pack('<%di'%len(ids),*ids)).hexdigest()
        events=list(map(json.loads,(folder/'scheduler.jsonl').read_text().splitlines()))
        lookup=next(e for e in events if e['event']=='lookup')
        grid=[e['length'] for e in events if e['event']=='prefill']
        assert lookup['mode']=='2' and lookup['scoped'] and r['prompt_ids_equal'] and r['usage_ok'] and r['stopped']
        assert lookup['local']==r['cached'] and sum(grid)+lookup['local']==r['prompt']
        item=dict(task=job,prompt=r['prompt'],cached=r['cached'],original=lookup['original'],selected=lookup['selected'],chunks=len(grid),
                  tail=' '.join(map(str,grid[-3:])),out=len(ids),same=sha==references[job]['id_hash'] and hashlib.sha256(txt.encode()).hexdigest()==references[job]['text_hash'])
        print('Evicted',item,flush=True)
        results.append(item)
    save(H/'tables/eviction.csv',results)
