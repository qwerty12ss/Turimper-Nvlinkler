"""One independent clean 128K crossover. Use our own private client between full pairs."""
import sys,os,shutil,csv,json
from pathlib import Path
ORDER="033030030330"
def warm(main,k):
    argv=sys.argv[:]
    try:
        tag='warm'+str(k)
        if (Path(os.environ['T'])/'results'/tag/'done').exists():return
        sys.argv=[argv[0],tag,str(k),','.join('18:clean:fox' for _ in ORDER)]
        print('warm crossover',k,ORDER,flush=True)
        main()
    finally:sys.argv=argv
def run(main):
    argv=sys.argv[:]
    flag=os.environ['PP_MODE']
    assert argv[1]=='clean512p0' and Path.cwd().name=='tp2-H17-prefill-1216'
    try:
        warm(main,256)
        for i in [3,2,1,0]:
            tag='solo128p'+str(i)
            if (Path(os.environ['T'])/'results'/tag/'done').exists():continue
            sys.argv=[argv[0],tag,'128','18:clean:fox','--new']
            os.environ['PP_MODE']=str(i)
            print('128K independent ablation',i,flush=True)
            main()
        warm(main,128)
    finally:
        sys.argv=argv
        os.environ['PP_MODE']=flag
def install(u):
    shutil.copyfile(Path(__file__),u/'tp2_ablation.py')
    p=u/'collect.py'
    s=p.read_text()
    old="if __name__=='__main__':main()"
    assert s.count(old)==1
    if 'tp2_ablation.run(main)' in s:raise ValueError('Already instrumented')
    s=s.replace(old,"""if __name__=='__main__':
    if sys.argv[1]=='clean512p0':
        import tp2_ablation
        tp2_ablation.run(main)
    if sys.argv[1]=='bits512p3':
        import tp2_ablation
        tp2_ablation.warm(main,512)
    main()""")
    s=s.replace('    for f,val in {',"""    if path.name.startswith('warm'):
        import tp2_ablation
        cfg['prefill17']=int(tp2_ablation.ORDER[int(path.name.split('-')[1])])
    for f,val in {""")
    compile(s,str(p),'exec')
    tmp=p.with_suffix('.next')
    tmp.write_text(s)
    tmp.replace(p)
def export():
    u=Path(os.environ['B'])/'live'
    ref=json.loads((u/'results/clean128p0/results.jsonl').read_text().splitlines()[0])
    records=[]
    for i in [3,2,1,0]:
        p=u/'results'/f'solo128p{i}'
        assert (p/'done').exists()
        r=json.loads((p/'results.jsonl').read_text())
        assert all(r[k]==ref[k] for k in ['generated','id_hash','text_hash','images','image_tokens','local_count','cached','answer_ok','stopped','windows','accepted'])
        records.append(dict(mode=i,same_ids=True,same_text=True,**{k:r[k] for k in 'tag cached image_tokens local_count generated prefill_s ttft_s visible_s wall_s decode_tps accepted_pct windows window_ms answer_ok stopped'.split()}))
    with open('tp2_ablation.csv','w') as f:
        out=csv.DictWriter(f,fieldnames=records[0],lineterminator='\n');out.writeheader()
        out.writerows(records)
    for r in records:print(r['mode'],r['prefill_s'],100*(records[-1]['prefill_s']/r['prefill_s']-1))
if __name__=='__main__':
    if sys.argv[1:] == ['--install']:install(Path(os.environ['B'])/'live')
    else:export()
