"""Reissue actual OpenAI tool trajectories. Never invoke generated code during replay."""
from driver19 import *
sys.path.insert(0,str(D))
import kl
def replay(trace,suffix,arms,audit=False):
    work=raw/trace
    assert (work/'done').exists()
    rows=list(map(json.loads,(work/'requests.jsonl').read_text().splitlines()))
    def name(a):return suffix+a
    for arm in arms:
        client=Agent(arm,name(arm),audit)
        for rec in rows:
            ref=rec['row']
            row,msg=client.call(rec['idx'],rec['p'],rec['s'],rec['task'])
            assert row['prompt_hash']==ref['prompt_hash']
            if row['cached']!=ref['cached']:print('APC_DIFF',row['tag'],row['cached'],ref['cached'])
            if row['id_hash']!=ref['id_hash'] or row['message_hash']!=ref['message_hash']:print('OUTPUT_DIFF',row['tag'],ref['id_hash'][:9])
            if audit and arm!='H15':
                a=f"{name('H15')}-{rec['idx']:03d}"
                b=row['tag']
                result=kl.compare(a,b)
                with (D/'results'/f'{name(arm)}.kl').open('a') as f:f.write(json.dumps(result)+'\n')
                if not(result['n']==result['m']==result['common']==result['positions']==result['same_bits'] and not result['bad_argmax'] and not result['max']):
                    print('KL_DIFF',result)
                else:
                    for part in ('0.raw','1.raw'):(raw/b/part).unlink()
        if os.getenv('H22_DEFER')=='1':
            from deferred import drain
            drain(D,raw,name(arm))
        if client.bank:client.bank.close()
        client.s.close()
        print('END',name(arm),flush=True)
if __name__=='__main__':replay(sys.argv[1],sys.argv[2],sys.argv[3].split(','),'audit' in sys.argv)
