def setup(change):
    change('hc14.py',"    if '.mlp_hyper_connection.' not in getattr(getattr(block,'input_mix_weight_up',None),'prefix',''):return base_gate(x,g,c)", """    prefix=getattr(getattr(block,'input_mix_weight_up',None),'prefix','')
    if '.mlp_hyper_connection.' not in prefix:
        if '.attn_hyper_connection.' not in prefix:return base_gate(x,g,c)
        import pp20
        if not (pp20.mode & 32768):return base_gate(x,g,c)
        assert mode==2 and not pending and g.shape==x.shape and g.dtype==x.dtype and g.stride(1)==x.stride(1)==1
        direct(x,g,mode)
        return dst.clone().narrow(0,2304*gpu,2304)""")
    change('hc14.py','    if not pending:return base_get(x)',"""    if not pending:
        import pp20
        if pp20.mode&32768 and x.shape==(2304,2048):
            assert x.is_contiguous() and x.storage_offset()==gpu*2304*2048 and x.untyped_storage().nbytes()==4608*2048*2
            return x.as_strided((4608,2048),(2048,1),0)
        return base_get(x)""")
