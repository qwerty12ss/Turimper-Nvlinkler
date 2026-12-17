"""Statically lower the modified attention load to SM75 with Triton, without touching a GPU."""
import os,sys,importlib.util,tempfile,inspect
from pathlib import Path
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
d=Path(__file__).parent
sample=Path(sys.argv[2])/'.build/site/vllm/v1/attention/ops/triton_unified_attention.py'
src=Path(sys.argv[1])/'.build/site/vllm/v1/attention/ops/triton_attention_helpers.py'
with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
    os.environ.update(TRITON_CACHE_DIR=tmp,TRITON_DUMP_DIR=tmp,TRITON_OVERRIDE_DIR=tmp)
    import triton
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    h=src.read_text().replace('from vllm.triton_utils import tl, triton','import triton\nfrom triton import language as tl')
    text=sample.read_text()
    h+='\n'+text[text.index('@triton.jit'):text.index('@triton.jit\ndef reduce_segments')]
    h=h.replace('float8_info.min','-448.0').replace('float8_info.max','448.0')
    j=Path(tmp)/'unittest_far11.py'
    j.write_text(h)
    spec=importlib.util.spec_from_file_location('unittest_far11',j)
    mod=importlib.util.module_from_spec(spec);sys.modules['unittest_far11']=mod;spec.loader.exec_module(mod)
    kernel=mod.kernel_unified_attention
    s=inspect.signature(kernel.fn)
    for active in (False,True):
        sig={};con={}
        for i,k in enumerate(kernel.arg_names):
            if i in kernel.constexprs:
                sig[k]='constexpr';v=s.parameters[k].default
                con[k]=v if v is not inspect._empty else False
            elif k in ('block_tables_ptr','seq_lens_ptr','far11_state','query_start_len_ptr'):sig[k]='*i32'
            elif k in ('output_ptr','query_ptr','key_cache_ptr','value_cache_ptr','far11_bank'):sig[k]='*fp16'
            elif k.endswith('_ptr'):sig[k]='*fp32'
            elif k in ('scale','q_scale','k_scale','v_scale','out_scale','softcap'):sig[k]='fp32'
            elif k=='num_seqs':sig[k]='i32'
            else:sig[k]='i64'
        con.update(ENABLE_FAR11=active, IS_3D=True, num_query_heads=8,num_queries_per_kv=8,
            BLOCK_SIZE=128,TILE_SIZE=64,HEAD_SIZE=128,HEAD_SIZE_PADDED=128,SLIDING_WINDOW=2048,
            USE_CAUSAL=True,MAX_MM_RANGES=0,R_SWA_WINDOW=0,stride_k_cache_3=1,stride_v_cache_3=1,
            BLOCK_Q=2,BLOCK_M=16,NUM_SEGMENTS_PER_SEQ=16)
        binary=triton.compile(ASTSource(kernel,sig,con),target=GPUTarget('cuda',75,32),
                              options={'num_warps':4,'num_stages':2})
        print('SM75',active,len(binary.asm['cubin']),'bytes',binary.metadata.shared,'smem bytes')

