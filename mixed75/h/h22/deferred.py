"""Client trusted receipt and separate completion audit. No optimizer waits on the response path."""
import os,time,json
from pathlib import Path
import h22_protocol as h22
def drain(d,raw,name):
    if os.environ.get('H22_DEFER')!='1':return
    file=d/'results'/f'{name}.jsonl'
    rows=[json.loads(line)for line in file.read_text().splitlines()]
    # Start with the only possibly outstanding event. The other results are all on disk.
    start=time.perf_counter()
    for i,r in enumerate(reversed(rows)):
        if not r['h22']:continue
        assert r['h22']['queued']
        root=raw/r['tag']
        ids=json.loads((root/'ids.json').read_text())
        info=h22.accept(root,ids,r['finish'],drain=True)
        if i==0:r['outstanding_ms']=(time.perf_counter()-start)*1000
        r['h22']={**info,'audit_wait_ms':info['wait_ms'],'wait_ms':r['h22']['ack_ms'],'deferred':True}
    temp=file.with_suffix('.checked')
    temp.write_text(''.join(json.dumps(r)+'\n'for r in rows))
    temp.replace(file)
