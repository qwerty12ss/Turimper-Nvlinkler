from pathlib import Path
import os
eng,src=map(lambda x:Path(os.environ[x]),('eng','es'))
assert eng.name.startswith('tp2-H11-tests-') and eng!=src
p=src/'resident.py'
s=p.read_text()
a=s.index("    self.pool=tuple(")
b=s.index("        start+=n",s.index("            scale=banks"))
s=s[:a]+'''    self.scales=[]
    for key in ('w13_weight_scale','w2_weight_scale'):
        ref=banks[0][key]
        assert ref.dtype==torch.float16 and ref.is_cuda and ref.is_contiguous()
        target=ref.new_empty((self.slots,*ref.shape[1:]))
        self.scales.append(target)
        off=0
        for l,n in enumerate(self.cap):
            dst=target[off:off+256]
            src=banks[l][key]
            assert src.shape==dst.shape and src.stride()==dst.stride() and src.dtype==dst.dtype
            torch.index_select(src,0,self.order[l,:n],out=dst[:n])
            src.data=dst
            assert src.data_ptr()==dst.data_ptr()
            off+=n
        assert off==self.slots
    assert sum(x.nbytes for x in self.scales)==168*2**20
    del ref,src,dst
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    print('H11 scales alias ready',rank,168,flush=True)
'''+s[a:s.index("            scale=banks")].replace('    scratch=torch.empty(4*2**20,device=\'cuda\',dtype=torch.uint8)\n','')+s[b:]
a=s.index('    if ids.shape[0]==8:')
s=s[:a]+'''    assert impl.quant_config.w1_scale.data_ptr()==self.banks[l]['w13_weight_scale'].data_ptr()
    assert impl.quant_config.w2_scale.data_ptr()==self.banks[l]['w2_weight_scale'].data_ptr()
    assert getattr(impl,'_stage_scales',None) is None
'''+s[a:]
compile(s,'resident.py','exec')
(eng/'resident.py').write_text(s)
(Path(__file__).parent/'resident1.py').write_text(s)
