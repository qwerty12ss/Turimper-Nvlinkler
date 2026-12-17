"""Pure CPU fixtures for the lab patches against a read-only H12 checkout."""
import ast,hashlib,sys,subprocess,tempfile
from pathlib import Path
from types import SimpleNamespace as NS
import apc13_sched as apc
HERE=Path(__file__).resolve().parent
def run(base):
    B,C=2304,4608
    root='.build/site/vllm/v1'
    files=['core/kv_cache_utils.py','core/sched/scheduler.py','request.py']
    assert (base/'apc13-mode').read_text().strip()=='2'
    sources={f:(base/root/f).read_text() for f in files}
    assert 'from apc13_sched import filter_junction' in sources[files[1]]
    assert 'from apc13_sched import capture as capture_apc13' in sources[files[2]]
    assert 'apc13-mm-v1' in sources[files[0]]
    env=dict(cdiv=lambda a,b:(a+b-1)//b,MambaSpec=type('MambaSpec',(),{'block_size':B}),
             NONE_HASH=b'root',BlockHash=bytes,token_slice=lambda v,i,j:v[i:j])
    def pick(file,func,cls=None):
        nodes=ast.parse(sources[file] if file in sources else (base/root/file).read_text()).body
        if cls:nodes=next(x for x in nodes if isinstance(x,ast.ClassDef)and x.name==cls).body
        f=next(x for x in nodes if isinstance(x,ast.FunctionDef)and x.name==func)
        f.decorator_list=[]
        exec('from __future__ import annotations\n'+ast.unparse(f),env)
        return env[func]
    pick('kv_cache_interface.py','get_mamba_prefill_checkpoint_position')
    pick('kv_cache_interface.py','is_mamba_prefill_checkpoint_valid')
    split=pick(files[1],'_mamba_block_aligned_split','Scheduler')
    replay=pick('core/kv_cache_coordinator.py','replay_boundaries')
    reachable=pick('core/single_type_kv_cache_manager.py','reachable_block_mask','MambaManager')
    for f in ['_gen_mm_extra_hash_keys','_gen_lora_extra_hash_keys','_gen_prompt_embeds_extra_hash_keys',
              'generate_block_hash_extra_keys','generate_lookahead_block_hash_extra_keys','hash_block_tokens','get_request_block_hasher']:
        pick(files[0],f)
    sc=NS(mamba_block_size=B,block_size=B,hash_block_size=B,mamba_partial_cache_hit=False,
          use_eagle_block_drop=False,num_hash_lookahead_tokens=0,mamba_shared_prefix_checkpoint=False,
          mamba_prefill_checkpoint_alignment=None,mamba_has_prefill_checkpoint_blocks=False,
          max_num_scheduled_tokens=C,scheduler_config=NS(long_prefill_token_threshold=0),
          connector=None,need_mamba_block_aligned_split=True)
    def req(n=132109,mm='IF',salt='tenant1'):
        items=[NS(modality='image',identifier=label,mm_position=NS(offset=125844+1026*i,length=1024)) for i,label in enumerate(mm)]
        ids=[811]*n
        return NS(num_prompt_tokens=n,num_tokens=n,num_computed_tokens=0,shared_prefix_boundary=0,
                  mm_features=items,cache_salt=salt,lora_request=None,prompt_embeds=None,
                  _all_token_ids=ids,all_token_ids=ids,block_hashes=[])
    def chunks(mode,n,local,junction):
        r=req(n)
        selected=apc.decide(sc,r,local,junction,mode)
        r.shared_prefix_boundary=selected
        r.num_computed_tokens=local
        grid=[]
        while r.num_computed_tokens<n:
            length=split(sc,r,min(C,n-r.num_computed_tokens))
            assert length>0
            grid.append(length)
            r.num_computed_tokens+=length
        boundaries=list(replay(n,B,False))+([selected] if selected else [])
        mask=reachable(None,0,n//B,B,env['MambaSpec'](),False,retention_interval=0,reachable_boundaries=boundaries)
        retained=[(i+1)*B for i,yes in enumerate(mask) if yes]
        return grid,retained
    old=chunks('0',132109,124416,126720)
    assert old[0]==[2304,4608,781] and 126720 in old[1]
    for mode in ('1','2','3'):
        grid,mask=chunks(mode,132109,124416,126720)
        assert grid==[4608,2304,781] and 126720 not in mask and 131328 in mask
        assert chunks(mode,132109,131328,0)[0]==[781]
    assert len(chunks('0',131098,0,126720)[0])==30
    for mode in ('2','3'):
        grid,mask=chunks(mode,131098,0,126720)
        assert len(grid)==29 and 124416 in mask and 126720 not in mask
        assert grid==chunks('0',131098,0,0)[0]
    def hashes(mode,mm,salt='tenant1',lookahead=0,offset_delta=0):
        r=req(mm=mm,salt=salt)
        r.mm_features[-1].mm_position.offset+=offset_delta
        apc.read=lambda _:mode
        sentinel=[b'legacy']
        assert apc.capture(r,sentinel)==(None if mode=='2' else sentinel)
        f=env['get_request_block_hasher'](B,lambda x:hashlib.sha256(repr(x).encode()).digest(),lookahead)
        return f(r)
    for k in (0,1,7):
        a,b,c,d=[hashes('2',mm,lookahead=k) for mm in ('I','IF','FI','IF')]
        assert a[:54]==b[:54]==c[:54] and a[54]!=b[54]!=c[54] and b==d
        assert b[:54]==hashes('0','IF',lookahead=k)[:54]
        assert a[54]!=hashes('2','I',lookahead=k,offset_delta=1)[54]
        assert b[0]!=hashes('2','IF','tenant2',k)[0]
        assert hashes('0','I',lookahead=k)[54]==hashes('0','IF',lookahead=k)[54]
    for k in (128,256,512):
        n=k*1024
        hit=n//2304*2304
        grid,mask=chunks('2',n,0,0)
        warm=chunks('2',n,hit,0)[0]
        assert hit in mask and grid[-1:]==warm==[n-hit]
        print(k, 'cold',len(grid),'chunks, last',grid[-3:],'APC',hit, 'warm chunks',warm)
    print("history A, optional junction 126720",chunks('0',132109,124416,126720)[0],"->",chunks('2',132109,124416,126720)[0], "cold B suffix",chunks('2',132109,0,0)[0][-3:])
    assert chunks('2',132109,0,0)[0][-3:]==chunks('2',132109,124416,126720)[0]
    print('PASS: grid 2304/4608 -> 4608/2304, eviction fixture 30 -> 29, sparse mask, scoped hash, salt, lookahead')
if __name__=='__main__':run(Path(sys.argv[1]).resolve())
