"""Model read pressure from isolated medians. Not a simultaneous model trace."""
from pathlib import Path
import csv
D=Path(__file__).resolve().parent
def read(file,**kw):
    with (D/file).open() as f:
        rows=[r for r in csv.DictReader(f) if all(r[k]==str(v) for k,v in kw.items())]
    assert len(rows)==1,(file,kw,len(rows))
    return rows[0]
if __name__=='__main__':
    rows=[]
    window=1000*float(read('../runs/r5-tree/summary.csv',case='ALL',variant='base')['window'])
    for gpu in (3,4):
        blocks=[]
        def add(label,size,us,source):
            blocks.append(dict(gpu=gpu,group=label,bytes=int(size),us=float(us),proxy_gbs=size/float(us)/1000,source=source))
        for name,n,k,id in [('qkv',1280,2048,10),('o',2048,1024,9)]:
            f='lane14/summary.csv'
            m=read(f,gpu=gpu,label=name,stage='paired',variant=id)
            add(name,5*n*k*13//8,5*float(m['new_us']),f)
        f='static15/summary.csv'
        m=read(f,gpu=gpu,label='gate_up',stage='paired',variant=9)
        add('gate_up',5*6144*2048*13//8-int(m['saved']),m['new_us'],f)
        f='p13/flow.csv'
        m=read(f,gpu=gpu,label='down')
        add('down',5*2048*3072*13//8,m['new_us'],f)
        f='fc16/summary.csv'
        m=read(f,rank=gpu-3,variant='4_same_ca')
        add('fc',2048*10240*13//8,m['reference_us'],f)
        f='alias14/summary.csv'
        m=read(f,gpu=gpu,variant=9)
        add('D7',24576*2048*12//8+24576*2+6144*4,m['new_us'],f)
        proxy=max(row['proxy_gbs'] for row in blocks)
        for row in blocks:
            row['constant_speed_us']=row['bytes']/proxy/1000
            row['model_saving_us']=row['us']-row['constant_speed_us']
            row['window_share_pct']=100*row['model_saving_us']/window
        rows.extend(blocks)
        print(gpu,'proxy',round(proxy,1),'GB/s',[(r['group'],round(r['proxy_gbs'],1)) for r in blocks])
        print('time',round(sum(r['us'] for r in blocks),1),
              'potential',round(sum(r['model_saving_us'] for r in blocks),1),
              'share',round(sum(r['window_share_pct'] for r in blocks),3))
    with (D/'projection-pressure.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
