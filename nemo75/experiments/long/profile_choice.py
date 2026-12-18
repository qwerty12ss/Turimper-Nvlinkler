"""One end-to-end cold run at each length. Check long prefix signatures against controls."""
def try_kernel(session,tag,choice,configs):
    from batch.group import library
    results=[]
    old_call=bi.call
    old_chunk=session.chunk
    def dispatch(op,*args):
        if op.__name__=='batch_select':
            rows,first,stride,*data=args
            mode=choice(stride)
            if mode is not None:
                return old_call(library('radix').new_select,mode,*args)
        return old_call(op,*args)
    try:
        for length,width,optimized in configs:
            if length>200000 and width>4096 and min(v["free"] for v in results[-1]["mem"])<1100:continue
            print("DSA benchmark",length,width,optimized,time.strftime('%T'),flush=True)
            query=generate(session,here,length,.65,garden=True)
            session.chunk=width
            session.prefix=None
            m.place(m.prefetch_profile)
            sync()
            torch.cuda.empty_cache()
            for d in (0,1):torch.cuda.reset_peak_memory_stats(d)
            bi.call=dispatch if optimized else old_call
            row=session.ask(query,512,reuse=True)
            row.pop('text')
            row.update(length=length,chunk=width,optimized=optimized,
                       prefill_tps=round(1000*length/row['ttft_ms'],2),
                       mem=memory_stats(),signature=signature_of_prefix(session))
            assert row['cached']==0
            refs=[x for x in results if x['length']==length]
            if length==261632:
                refs.append(json.loads((here/'experiments/long/packed262.json').read_text())['cold'])
            row['checked']=len(refs)
            row['different']=[]
            for ref in refs:
                if ref['sha256']!=row['sha256']:row['different'].append('output')
                for k,v in row['signature'].items():
                    if ref['signature'][k]!=v:row['different'].append(k)
            results.append(row)
            (here/'experiments/long'/(tag+'.json')).write_text(json.dumps(results,indent=2))
            print('DSA result',length,width,optimized,row['prefill_tps'],row['decode_tps'],row['different'],row['mem'],flush=True)
            if row['different']:break
    finally:
        session.chunk=old_chunk
        bi.call=old_call
    cache.check(True)
    return results
