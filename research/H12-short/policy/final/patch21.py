"""Add vocabulary selection around the existing POLICY20 switch, preserving the TP protocol."""
from pathlib import Path
import ast,hashlib
HERE=Path(__file__).resolve().parent
LAB=HERE.parents[2]/'qwen4-35b-sm75-tp2-20261204/performance'
OLD=HERE.parent/'witness/span'
ORIG=LAB/'tp2-H11-H11K-engine-1216'
def sha(blob):return hashlib.sha256(blob).hexdigest()
def patch(src):
    assert 'lexicon21' not in src and "H12 prefix history" in src and '0<=arm12<=71' in src
    def once(a,b):
        nonlocal src
        assert src.count(a)==1,a
        src=src.replace(a,b)
    once('import index7\n','import index7\nimport lexicon21\nbank21=None\n')
    once('global head_weight,order,chosen,slim','global head_weight,order,chosen,slim,bank21')
    once('    chosen=torch.tensor(np.sort(order[:N]),device=w.device)',
         '    bank21=lexicon21.bank21(rank,order)\n    chosen=torch.tensor(np.sort(order[:N]),device=w.device)')
    once('def setup10(req):','def setup10(req,route21):')
    once('    arm12=0;mode13=0;prefill19=None',
         """    arm12=0;mode13=0;prefill19=None
    if updating and route21.requested>0 and (stage10!=3 or probe10):
        raise RuntimeError('H12 vocabulary requires active D3')""")
    once("            arm12=int((root/'policy12').read_text().strip())",'            arm12=route21.base')
    once('else -1,*check19]',"""else -1,*check19,
                           route21.encoded,route21.requested,route21.active,*route21.digest]""")
    once("        print('H12 prefix history',arm12,", "        print('H12 prefix history',route21.encoded,")
    once("    if updating:print('H12 tree',arm12,'rank',rank_base//124160,'option13',mode13,flush=True)", """    if updating:
        print('H12 tree',route21.encoded,'rank',rank_base//124160,'option13',mode13,flush=True)
        print('H12 lex',route21.encoded,'rank',rank_base//124160,'base',arm12,
              'requested',route21.requested,'active',route21.active,flush=True)""")
    once("    if mode in ('F','P'):\n        assert head_weight is not None",
         """    route21=lexicon21.OFF
    order21=order
    if mode in ('F','P'):
        assert head_weight is not None""")
    once("        toks=np.asarray(req.prefill_token_ids[-16384:],dtype=np.int64)-rank*124160",
         """        ids21=np.asarray(req.prefill_token_ids[-16384:],dtype=np.int64)
        if updating:
            order21,route21=lexicon21.read21(root,bank21,ids21)
        toks=ids21-rank*124160""")
    once("        mask[order]=True","        mask[order21]=True")
    once("        mask[order[:N-4096]]=False","        mask[order21[:N-4096]]=False")
    once("        arr=np.concatenate((order[:N-4096],recent,order[mask[order]][:4096-len(recent)])).astype(np.int32)",
         "        arr=np.concatenate((order21[:N-4096],recent,order21[mask[order21]][:4096-len(recent)])).astype(np.int32)")
    once('    setup10(req)','    setup10(req,route21)')
    compile(src,'d7.py','exec')
    return src
def reference():
    # Build exactly the same pre-patch source entirely in memory. Deliberately
    # do not execute the installer, touch the engine or create an active copy.
    s=(OLD/'install.py').read_text()
    s=s[s.index("old=d.read_text()"):s.index('compile(text,str(d)')]
    d=ORIG/'d7.py';exp={'e':ORIG,'d':d,'Path':Path}
    exec(compile(s,'policy20-strings','exec'),exp)
    return exp['text']
def check_p13(src):
    for anchor in ('N=24576','slim=w.index_select(0,chosen)','def init(w,rank):','def bind(x,w,rank):',
                  'torch.nn.functional.linear(x,slim)','def prepare(req):','def learn(tokens,count):',
                  'slots=torch.tensor(np.searchsorted(arr,tail).astype(np.int32)','tail=arr[-512:]',
                  'refresh.refresh9(','tree.online10(','slim.data_ptr(),chosen.data_ptr(),slots.data_ptr()'):
        assert anchor in src,anchor
    assert 'stage13' not in src and 'p13' not in src
    before=ast.parse(reference());after=ast.parse(src)
    frozen=lambda tree:{node.name:ast.dump(node) for node in tree.body if isinstance(node,ast.FunctionDef) and node.name not in ('init','setup10','prepare')}
    assert frozen(before)==frozen(after)
    return sha(src.encode())
if __name__=='__main__':
    s=reference();print('base',sha(s.encode()));print('patch',check_p13(patch(s)))
