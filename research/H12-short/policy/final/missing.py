from opportunity import *
from functools import lru_cache
import string,re
@lru_cache(None)
def word(i):
    try:return tok.decode_single_token_bytes(int(i))
    except KeyError:return b''
def norm(s):
    return s.decode('utf-8','replace').lower().strip(string.punctuation+' \r\n\t«»“”–—').encode('utf-8')
def inspect(d,arm):
    a,z=linked(d,parameters(arm),diag=True)
    mask=d.train[:,None]&(z[:,:,0]>=0)&(z[:,:,1]<0)&(np.arange(d.n)>0)[:,None]
    t,dep=np.nonzero(mask)
    gold=d.gz[t,dep]
    raw=d.raw[:,:112].reshape(-1,7,16)
    stream=d.raw[:,2160:2168][np.arange(8)[None,:]<d.count[:,None]]
    start=np.cumsum(d.count)-d.count
    valid=248320
    table={}
    groups={}
    def add(key,on):
        if on:table[key]=table.get(key,0)+1
        else:table.setdefault(key,0)
    def popmask(gold,ids):
        return bool(gold in ids)
    full=np.bincount(d.prompt[(d.prompt>=0)&(d.prompt<valid)],minlength=valid)
    for i,k,g in zip(t,dep,gold):
        key=word(g);clean=norm(key);left=word(d.gz[i,k-1] if k else d.raw[i,2152])
        prev=stream[:start[i]]
        add('total',1)
        add('new',g not in prev and full[g]==0)
        add('in_prompt',full[g])
        add('in_history',g in prev)
        add('in_any',g in prev or full[g])
        for h in (32,128,512,1024,4096,16384):
            add('prompt_'+str(h),g in d.prompt[-h:])
            add('history_'+str(h),g in prev[-h:])
        add('same_root',g==d.raw[i,2152])
        add('prev_output',g in d.raw[i-1,2160:2160+d.count[i-1]])
        add('right_id',k<6 and g in raw[i,k+1])
        add('top_all_current',g in raw[i])
        add('in_prev_true',g in d.raw[i-1,2144:2152])
        add('in_prev_pred',g in raw[i-1])
        add('in_prev_top_tree',g in d.raw[i-1,2016+10:2144:16])
        add('predicted',z[i,k,18]>=0)
        add('space',key.startswith(b' '))
        add('symbol_only',not clean)
        add('digits',bool(clean) and clean.isdigit())
        add('ascii',key.isascii())
        add('one_byte',len(key)==1)
        add('id_lt_1024',g<1024)
        add('id_lt_256',g<256)
        add('id_gt_32000',g>32000)
        for tag,ids in [('curr',raw[i,k]),('past',raw[i-1].ravel()),('all',raw[i].ravel())]:
            words=[word(int(x)) for x in ids]
            add('case_'+tag,key.lower() in [x.lower() for x in words])
            add('stripped_'+tag,bool(key.strip()) and key.strip() in [x.strip() for x in words])
            add('norm_'+tag,bool(clean) and clean in [norm(x) for x in words])
            add('is_plan_'+tag,any(x.startswith(key) for x in words))
            add('is_long_'+tag,any(len(x) and key.startswith(x) for x in words))
            add('gap_left_'+tag,any((left+key).endswith(x) and len(x)>len(key) for x in words))
        if k<6:
            joined=False
            for x in raw[i,k]:
                u=word(x)
                if len(u) and key.startswith(u):
                    for y in raw[i,k+1]:
                        if u+word(y)==key:joined=True
            add('joined',joined)
    return table
if __name__=='__main__':
    data=[task(n) for n in ('seo','scene')]
    rows=[]
    for arm in (38,52,71):
        st=[inspect(d,arm) for d in data]
        for key in st[0]:
            rows.append(dict(arm=arm,source=key,seo=st[0][key],scene=st[1][key],total=st[0][key]+st[1][key]))
    save('final/missing.csv',rows)
    for key in st[0]:
        print(key,*[r['total'] for r in rows if r['source']==key])
