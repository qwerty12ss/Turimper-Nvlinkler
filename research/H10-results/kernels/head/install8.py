from pathlib import Path
import csv,shutil,json,sys
D=Path(__file__).resolve().parent
engine=Path(sys.argv[1]).resolve()
assert engine==D.parent.parent/'tp2-H10-engine-1215'
assert (engine/'STOP').exists() or (engine/'engine.log').read_text().find('Finished server process')>=0
dest=engine/'.build/site/vllm/model_executor/layers/logits_processor.py'
assert dest.is_file() and not dest.is_symlink() and dest.stat().st_nlink==1
source=dest.read_text()
key='        tp_size = lm_head.tp_size\n\n        logits = self._apply_head(lm_head, hidden_states, embedding_bias)'
assert source.count(key)==1 and 'h10_head' not in source
rows=list(csv.DictReader((D/'head8.csv').open()))
def good(m):
    a=[r for r in rows if int(r['mode'])==m]
    return len(a)==2 and len(set(r['gpu'] for r in a))==2 and all(int(r[k])==0 for k in ('differing','local_errors','top1_errors','tile_errors') for r in a)
def time(m):
    return max(float(r['us']) for r in rows if int(r['mode'])==m)
eligible=[m for m in range(6) if good(m)]
if not eligible:sys.exit('Exact full-vocab kernel unavailable')
mode=min(eligible,key=time)
print('winner',mode,time(mode),'H9',time(-1))
for f in ['head10.so','h10_head.py']:
    assert not (engine/f).is_symlink()
    shutil.copyfile(D/f,engine/f)
snippet='''
        if (tp_size==2 and self.org_vocab_size==248320 and hidden_states.shape==(8,2048)
            and hidden_states.is_contiguous() and hidden_states.is_cuda
            and hidden_states.dtype==torch.float16 and lm_head.weight.dtype==torch.float16
            and lm_head.weight.shape==(124160,2048) and lm_head.weight.is_contiguous()
            and self.soft_cap is None and self.scale==1.0 and embedding_bias is None
            and not lm_head.shard_indices.num_org_vocab_padding):
            import k7log,h10_head,d7
            first=lm_head.shard_indices.org_vocab_start_index
            assert first in (0,124160)
            # H9 verifier, not the draft head. Keep exact local ties and TP tie order.
            pairs,tiles,shadow=h10_head.project(hidden_states,lm_head.weight,first//124160,MODE10,k7log.dest is not None,False)
            if not getattr(h10_head,'announced',False):
                print("H10.8 active MODE10",first,"capture",torch.cuda.is_current_stream_capturing(),flush=True)
                h10_head.announced=True
            if shadow is not None:k7log.take(shadow,first)
            gathered=tensor_model_parallel_all_gather(pairs,dim=-1).view(8,2,2)
            ranks=gathered[:,:,0].argmax(dim=-1,keepdim=True)
            return gathered[:,:,1].gather(dim=-1,index=ranks).squeeze(-1).to(torch.int64)
'''.replace('MODE10',str(mode))
source=source.replace(key,key.replace('\n\n','\n'+snippet+'\n'))
compile(source,str(dest),'exec')
dest.write_text(source)
(D/'selected.json').write_text(json.dumps(dict(mode=mode,us=time(mode),H9=time(-1))))
