"""Local exact A/B, graphs only. Run using lab.sh gate.py /absolute/path/bench.py."""
from pathlib import Path
import sys,os,ctypes as C,csv,json,tempfile,hashlib,importlib.util,subprocess
import statistics as S,random,time,math,shutil,argparse
os.umask(0o077)
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['OMP_NUM_THREADS']='1'
D=Path(__file__).resolve().parent
LAB=D.parents[2]/'qwen4-35b-sm75-tp2-20261204/performance/tp2-H11-H11K-engine-1216'
V=LAB/'.build/site/vllm/v1/attention/ops'
def source():
    h=(V/'triton_attention_helpers.py').read_text().replace('from vllm.triton_utils import tl, triton','import triton\nfrom triton import language as tl')
    text=(V/'triton_unified_attention.py').read_text()
    h+='\n'+text[text.index('@triton.jit'):text.index('def _is_gemma3_attention(')]
    return h.replace('float8_info.min','-448.0').replace('float8_info.max','448.0')
def module(where,code):
    name='datt12ref'
    path=where/(name+'.py')
    path.write_text(code)
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
    return mod
def csvsave(path,rows):
    temp=path.with_suffix('.tmp')
    with temp.open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    temp.replace(path)
def run(ref,options):
    gpuids=subprocess.check_output(['nvidia-smi','-i','3,4','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
    vi=os.environ.get('CUDA_VISIBLE_DEVICES','')
    assert len(gpuids)==2 and (vi==','.join(gpuids) or vi=='3,4')
    if vi!='3,4':os.environ['CUDA_VISIBLE_DEVICES']='3,4'
    import torch,datt12
    assert torch.cuda.device_count()==2
    PAGES=2304
    profiles={i:[] for i in options.ids}
    covered=0
    template=source()
    dt16=torch.float16;dt32=torch.float32;i32=torch.int32
    class Item:
        def __init__(self,blocks,step=256,pitch=1024):
            self.page=PAGES
            self.q=torch.randn((8,pitch),device='cuda',dtype=dt16)[:,:1024].view(8,8,128)
            kv=torch.randn((blocks,PAGES,1,step),device='cuda',dtype=dt16)
            self.k=kv[...,:128];self.v=kv[...,128:256]
            self.table=(torch.randperm(256,device='cuda',dtype=i32)%blocks).view(1,-1)
            self.buf=torch.empty((4,130,16,16),dtype=dt32,device='cuda')
            self.lens=torch.tensor([131072],dtype=i32,device='cuda')
            self.starts=torch.tensor([0,8],dtype=i32,device='cuda')
            self.gain=1/math.sqrt(128)
            def outputs():
                return [torch.full(sz,77.,device='cuda',dtype=dt32) for sz in [(8,8,16,128),(8,8,16),(8,8,16)]]+[torch.full((8,8,128),2.,device='cuda',dtype=dt16)]
            self.ref=outputs();self.alt=outputs()
        def bind(self,l,qsize):
            self.lens.fill_(l);self.starts[1]=qsize
        def call(self,j,reduce=True):
            o,m,s,y=self.ref if j==-1 else self.alt
            q,k,v=self.q,self.k,self.v
            if j<0:
                ref.kernel_unified_attention[(5,1,16)](
                    output_ptr=y,query_ptr=q,key_cache_ptr=k,value_cache_ptr=v,sink_ptr=None,
                    block_tables_ptr=self.table,seq_lens_ptr=self.lens,alibi_slopes_ptr=None,qq_bias_ptr=None,
                    scale=self.gain,q_scale=None,k_scale=None,v_scale=None,out_scale=1.,softcap=0.,
                    num_query_heads=8,num_queries_per_kv=8,block_table_stride=self.table.stride(0),
                    query_stride_0=q.stride(0),query_stride_1=q.stride(1),
                    output_stride_0=y.stride(0),output_stride_1=y.stride(1),qq_bias_stride_0=0,
                    BLOCK_SIZE=self.page,TILE_SIZE=16,HEAD_SIZE=128,HEAD_SIZE_PADDED=128,USE_ALIBI_SLOPES=False,
                    USE_ALIBI_SQRT=False,USE_QQ_BIAS=False,USE_SOFTCAP=False,USE_SINKS=False,
                    SLIDING_WINDOW=2048,USE_CAUSAL=True,USE_PER_SEQ_CAUSAL=False,per_seq_causal_ptr=None,
                    USE_MM_PREFIX=False,MAX_MM_RANGES=0,mm_prefix_range_ptr=None,rswa_prefix_lens_ptr=self.lens,
                    R_SWA_WINDOW=0,USE_R_SWA=False,
                    stride_k_cache_0=k.stride(0),stride_k_cache_1=k.stride(1),stride_k_cache_2=k.stride(2),stride_k_cache_3=k.stride(3),
                    stride_v_cache_0=v.stride(0),stride_v_cache_1=v.stride(1),stride_v_cache_2=v.stride(2),stride_v_cache_3=v.stride(3),
                    query_start_len_ptr=self.starts,BLOCK_Q=2,num_seqs=1,BLOCK_M=16,NUM_SEGMENTS_PER_SEQ=16,
                    USE_FP8=False,IS_3D=True,segm_output_ptr=o,segm_max_ptr=m,segm_expsum_ptr=s,KV_QUANT_MODE=0)
            else:
                datt12.launch(j,q,k,v,self.table,self.lens,self.starts,o,m,s,self.buf,self.gain)
            if reduce:
                ref.reduce_segments[(8,8)](y,o,m,s,self.lens,1,8,1.,y.stride(0),y.stride(1),
                                self.table.stride(0),16,128,128,self.starts,2,16,False,ACTIVE_WINDOW_SIZE=2048)
        def verify(self,j):
            # Reset all lanes to sentinels to test masks and invalid graphs.
            for x in self.alt:x.fill_(77. if x.dtype==dt32 else 2.)
            self.call(j)
            nd=[]
            for a,b in zip(self.ref,self.alt):
                mode=torch.int32 if a.dtype==dt32 else torch.int16
                nd.append((a.view(mode)!=b.view(mode)).sum())
            return torch.stack(nd).tolist()
    rows=[];times=[]
    def capture(parts,id,stream):
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=stream):
            for x in parts:x.call(id)
        return g
    errors={}
    cases=[(l,8) for l in [8,15,16,17,31,32,63,64,127,128,253,511,1024,2031,2046,2048,2049,2050,2303,2304,2305,4607,4608,4609]]
    cases.extend([(k*1024+j,8) for k in (128,256,512) for j in range(16)])
    cases.extend([(129024+j,j) for j in range(9)])
    cases.extend([(0,0),(512*1024+721,8),(257*1024,8),(401221,8)])
    cases=cases[:6]+cases[23::9] if options.quick else cases
    variants=options.ids
    print('cases',len(cases),'variants',variants,flush=True)
    for rank in [0,1]:
        torch.cuda.set_device(rank)
        assert torch.cuda.get_device_capability()==(7,5) and '2080 Ti' in torch.cuda.get_device_name()
        stream=torch.cuda.Stream(device=rank)
        with torch.inference_mode(),torch.cuda.stream(stream):
            torch.cuda.manual_seed(1101+rank)
            parts=[Item(7,256,1024) for _ in range(5)]
            ext=Item(7,256,1280)
            ctl={j:[0]*4 for j in variants}
            checked=0
            for i,(l,qsize) in enumerate(cases):
                ex=parts[i%5] if i%2==0 else ext
                ex.bind(l,qsize)
                if i%3==0:ex.q.normal_()
                if i%11==1:ex.q.zero_()
                if i%11==4:ex.q.mul_(8.)
                for x in ex.ref:x.fill_(77. if x.dtype==dt32 else 2.)
                ex.call(-1)
                for j in variants:
                    diff=ex.verify(j)
                    if sum(diff)>0 and sum(ctl[j])==0:
                        print('mismatch',rank,l,qsize,j,diff,flush=True)
                        for n,(b,t) in enumerate(zip(ex.ref,ex.alt)):
                            if not diff[n]:continue
                            ii=tuple((b!=t).nonzero()[0].tolist()) if (b!=t).any() else tuple(0 for _ in b.shape)
                            print('first',n,ii,b[ii].item(),t[ii].item(),flush=True)
                    for n,val in enumerate(diff):ctl[j][n]+=val
                checked+=1
            print('bitdiff',rank,ctl,flush=True)
            errors[rank]=ctl
            (D/'verify.json').write_text(json.dumps(errors,indent=2))
            # Capture five separate layer inputs and outputs, paired graph replay.
            for i,x in enumerate(parts):
                x.bind(131072+19200+11*i,8)
                x.q.normal_()
                x.call(-1)
                for j in variants:x.call(j)
            graphs={j:capture(parts,6 if j==-1 else j,stream) for j in [-1]+variants}
            for repeat in range(18):
                for graph in graphs.values():graph.replay()
            stream.synchronize()
            pairs=options.rounds
            rng=random.Random(5992+rank)
            event=lambda:torch.cuda.Event(enable_timing=True)
            events=[]
            for it in range(pairs):
                order=variants.copy();rng.shuffle(order)
                for j in order:
                    ab=[-1,j] if rng.choice([False,True]) else [j,-1]
                    for current in ab:
                        gg=graphs[current]
                        gg.replay()
                        st=event();ed=event()
                        st.record()
                        for _ in range(options.iters):gg.replay()
                        ed.record()
                        events.append((it,j,current,st,ed))
            stream.synchronize()
            details={}
            for it,j,current,st,ed in events:
                us=1000*st.elapsed_time(ed)/options.iters
                times.append(dict(gpu=rank+3,pair=it,variant=j,arm=current,us=us))
                details.setdefault((it,j),{})[current]=us
            for j in variants:
                old=[details[i,j][-1] for i in range(pairs)]
                new=[details[i,j][j] for i in range(pairs)]
                gain=[a-b for a,b in zip(old,new)]
                rows.append(dict(gpu=rank+3,variant=j,cases=checked,segm_bitdiff=ctl[j][0],max_bitdiff=ctl[j][1],
                                 l_bitdiff=ctl[j][2],output_bitdiff=ctl[j][3],
                                 v6_us=round(S.median(old),4),new_us=round(S.median(new),4),
                                 saving_us=round(S.median(gain),4),wins=sum(x>0 for x in gain),pairs=pairs))
            csvsave(D/'summary.csv',rows)
            csvsave(D/'timings.csv',times)
            print('rank',rank,'summary',[(r['variant'],r['new_us'],r['saving_us'],r['wins']) for r in rows if r['gpu']==3+rank],flush=True)
            del graphs,parts,ext
    files=[D/n for n in ('datt12.py','datt12.cu','bench.py','libdatt12.so','build.sh')]
    files.extend([V/'triton_attention_helpers.py',V/'triton_unified_attention.py'])
    (D/'verified.json').write_text(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=2)+'\n')
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--ids',type=int,nargs='+',default=list(range(10,30)))
    parser.add_argument('--iters',type=int,default=10)
    parser.add_argument('--rounds',type=int,default=13)
    parser.add_argument('--quick',action='store_true')
    opt=parser.parse_args()
    with tempfile.TemporaryDirectory(dir='/dev/shm') as td:
        os.environ.update(TRITON_CACHE_DIR=td,CUDA_CACHE_PATH=td,TMPDIR=td)
        r=module(Path(td),source())
        run(r,opt)
if __name__=='__main__':main()
