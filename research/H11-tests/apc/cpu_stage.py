"""Offline proxy, not server timings. Replays exact request text and original encoded bytes."""
from inputs import Data,cases,DIR
from PIL import Image,ImageOps
from io import BytesIO
from time import perf_counter as clock
import statistics,json,pybase64
from blake3 import blake3
import os
os.umask(0o077)
data=Data()
report={}
for case in [cases(False)[i] for i in [0,3,4]]:
    orig=[data.urls[k].partition(',')[-1] for k in case.images]
    msg=data.msg(case)
    samples=[]
    for i in range(8):
        t0=clock()
        payloads=[pybase64.b64decode(raw,validate=True) for raw in orig]
        t1=clock()
        for raw in payloads:
            with Image.open(BytesIO(raw)) as im:
                im=ImageOps.exif_transpose(im)
                im.load()
                if im.mode!='RGB':im=im.convert('RGB')
        t2=clock()
        for raw in payloads:blake3(raw).digest()
        t3=clock()
        plain=data.encoder.render_tokens(msg,reasoning_effort=case.effort,add_generation_prompt=True)
        t4=clock()
        if i:samples.append([t1-t0,t2-t1,t3-t2,t4-t3])
    report[case.label]={'images':len(orig),'repeats':len(samples),'median_ms':dict(zip(
        ['b64','png_pillow','blake3_payload_only','native_text'],
        [round(statistics.median(col)*1000,4) for col in zip(*samples)]))}
print(json.dumps(report,indent=2))
(DIR/'cpu-reference.json').write_text(json.dumps(report,indent=2)+'\n')
