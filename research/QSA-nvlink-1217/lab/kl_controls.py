"""CPU controls for the same unmodified comparator used during the GPU audits.
The synthetic cases are separate from all real requests.
"""
from pathlib import Path
import tempfile,runpy,json,math,shutil,csv,hashlib
import numpy as np
from aggregate import A,load,save

def main():
    rows=[]
    with tempfile.TemporaryDirectory(prefix='qnv-klcheck-') as name:
        d=Path(name)
        (d/'lab').mkdir()
        (d/'root').write_text(name)
        code=d/'lab/kl.py'
        shutil.copyfile(A/'lab/kl.py',code)
        h=hashlib.sha256(code.read_bytes()).hexdigest()
        compare=runpy.run_path(str(code))['compare']
        def put(label,x):
            p=d/label;p.mkdir()
            ids=x.argmax(axis=1).tolist()
            (p/'ids.json').write_text(json.dumps(ids))
            np.save(p/'first.npy',x[0])
            for rank in [0,1]:
                a=x[1:,rank*124160:(rank+1)*124160]
                a.tofile(p/f'{rank}.raw')
                (p/f'{rank}.lengths').write_bytes(bytes([len(a)]))
        def trial(label,y,prefix,count,identical,changes,flips):
            put(label,y)
            r=compare('ref',label)
            assert (r['common'],r['positions'],r['same_bits'],r['changed_logits'],r['changed_ids'],r['bad_argmax'])==(prefix,count,identical,changes,flips,0),r
            rows.append(dict(source_sha256=h,**r))
            return r
        x=np.zeros((4,248320),dtype=np.float16)
        x[np.arange(4),[0,1,124160,248319]]=1
        put('ref',x)
        assert trial('same',x.copy(),4,4,4,0,0)['max']==0
        for label,i,j in [('first',0,123),('left',1,124159),('right',2,124161),('last',3,248318)]:
            y=x.copy();y[i,j]=-.5
            r=trial(label,y,4,4,3,1,0)
            p=1/(248319+math.e)
            expected=math.log1p(p*math.expm1(-.5))+.5*p
            assert math.isclose(r['max'],expected,abs_tol=1e-14)
            assert math.isclose(r['mean'],expected/4,abs_tol=1e-14)
        y=x.copy();y[2,124160]=np.nextafter(np.float16(1),np.float16(2))
        r=trial('one_FP16_step',y,4,4,3,1,0)
        assert 0<r['max']<1e-9 and r['max_abs']==2**-10
        y=x.copy();y[1,248319]=2;y[2,10]=7
        r=trial('first_divergence',y,1,2,1,1,1)
        assert r['max']>0
        y=x.copy();y[2,187]=np.float16(-0.)
        r=trial('signed_zero',y,4,4,3,0,0)
        assert r['max']==0
        y=x.copy();y[1,999]=np.nan
        put('nonfinite',y)
        try:compare('ref','nonfinite')
        except AssertionError:pass
        else:raise AssertionError('nonfinite input was accepted')
    save('synthetic_kl_controls',rows)
    print('Synthetic controls OK: exact, first, left, right, last, one FP16 step, divergent prefix, signed zero, nonfinite')
if __name__=='__main__':main()
