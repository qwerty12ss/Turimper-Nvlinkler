from six15 import *
assert (L/'six.done').is_file()
k=512
t='scene'
salt=(L/f'salt-{k}-{t}').read_text()
s.headers[HEADER]=issue(key,'benchmark',f'{k}.{t}',auth,salt)
bench.salt=salt
tag='C15-512-scene'
out=R/tag
out.mkdir(mode=0o700)
pos,graph=config(tag,'H15',k)
bench.measure(s,BASE,out,k,t,546816)
meta=logs(pos,graph)
a=get(out/(t+'.json'))
assert a['matched_ids'] and a['finish']=='stop' and meta['clean'] and meta['repair']==2
assert get(out/'ids.json')==get(R/'H15-512-scene-warm'/'ids.json')
print('Trace equal',a['generated'],a['windows'])
