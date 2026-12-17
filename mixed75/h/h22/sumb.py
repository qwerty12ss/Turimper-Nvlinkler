from summary import *
def check(a,b):
    assert len(a)==len(b)
    for r,s in zip(a,b):
        for key in ('id_hash','message_hash','prompt_hash','generated','windows','accepted','cached'):
            assert r[key]==s[key],(key,r['tag'],r[key],s[key])
        for k in ('rows','available','trained_windows','teacher_hits','teacher_rows','steps','source','publishes','skips','norm_err','rms','tokens','modified'):
            assert r['h22'][k]==s['h22'][k],(k,r['tag'],r['h22'][k],s['h22'][k])
def complete(path,t):
    p=D/'results'/f'{path}.jsonl'
    if not p.exists():return False
    r=read(path)
    return len(r)==len(read(t)) and not any(x['h22'].get('queued') for x in r)
def reports(prefix='b',spec=None):
    rows=[]
    for arm in (spec or ['Ctrl','P','D','I','J','DIJ','CAB','Full','Sync']):
        both=[]
        for t in ['real1','code1']:
            suff=prefix+arm+t[0]
            key=suff+'WSP_11'
            if not complete(key,t):continue
            val=validated(t,key)
            both+=val
            if arm=='Ctrl':rows.append(agg(validated(t,suff+'H15'),'H15',t))
            if arm=='Sync':check(val,validated(t,prefix+'Full'+t[0]+'WSP_11'))
            audit=('FullAudit' if prefix=='b' else 'CAudit')+t[0]+'WSP_11'
            if arm=='Full' and complete(audit,t):check(val,validated(t,audit))
            rows.append(agg(val,arm if arm!='Ctrl' else 'H19',t))
        if len(both)!=len(read('real1'))+len(read('code1')):continue
        if arm=='Ctrl':
            rows.append(agg(validated('real1',prefix+'CtrlrH15')+validated('code1',prefix+'CtrlcH15'),'H15','all'))
        rows.append(agg(both,arm if arm!='Ctrl' else 'H19','all'))
    for x in rows:
        ctrl={y['arm']:y for y in rows if y['trace']==x['trace']}
        x['gain15']=100*(x['rate']/ctrl['H15']['rate']-1) if 'H15' in ctrl else 0
        x['gain19']=100*(x['rate']/ctrl['H19']['rate']-1) if 'H19' in ctrl else 0
        x['saved19']=ctrl.get('H19',x)['windows']-x['windows']
        print(x['arm'],x['trace'],x['windows'],x['saved19'],*[round(x[k],3)for k in ('rate','ms','pct','gain15','gain19','wall','wait_ms','wait_slots')])
    if rows:write(prefix+'-agents.csv',rows)
if __name__=='__main__':
    if 'c' in sys.argv:reports('c',['Ctrl','N','T','G','NTG','Edge','Full'])
    else:reports()
