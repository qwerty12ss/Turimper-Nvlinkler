from summary import *
def summarize(prefix):
    events=list(csv.DictReader(open(D/f'data/{prefix}-events.csv')))
    data=[r for r in csv.DictReader(open(D/f'data/{prefix}-nvml.csv')) if int(r['inside'])]
    rows=[]
    for b in sorted({int(x['bits'])for x in events}):
        for gpu in (3,4):
            q=[x for x in data if int(x['device'])==gpu and int(x['bits'])==b]
            ev=[float(x['median']) for x in events if int(x['bits'])==b and int(x['rank'])==gpu-3]
            assert len(ev)==2 and len(q)>0
            row=dict(bits=b,gpu=gpu,n=len(q),graph_us=1000*statistics.median(ev))
            for k in ('busy_pct','mem_busy_pct','power_W','used_MiB','sm_MHz','pcie_tx_KBs','pcie_rx_KBs','nv0','nv1'):
                row[k]=statistics.mean(float(x[k]) for x in q)
            row['link_rc']=','.join(sorted({x[k] for x in q for k in ('tx0_rc','tx1_rc','rx0_rc','rx1_rc')}))
            rows.append(row)
            print(b,gpu,len(q),*[round(row[k],2)for k in ('graph_us','busy_pct','mem_busy_pct','power_W','pcie_tx_KBs','pcie_rx_KBs')],row['link_rc'])
    write(prefix+'-profile.csv',rows)
if __name__=='__main__':summarize(sys.argv[1])
