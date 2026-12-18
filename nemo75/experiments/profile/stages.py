from torch.profiler import profile as torchprofile, ProfilerActivity
from collections import Counter
import re
def trace_steps(tag, output):
    m.reset()
    text = "Сосчитай все слова и напиши ответ цифрами. " * 56
    tokens = session.encode(text,'low')
    for tok in tokens[:128]:
        m.step(tok,False)
    for tok in tokens[128:136]:
        tok=m.step(tok,output) if not output else m.step(tok)
    sync()
    events = []
    with torchprofile(activities=[ProfilerActivity.CUDA]) as prof:
        for i in range(20):
            tok = m.step(tok if output else tokens[136+i], output)
        sync()
    for evt in prof.events():
        if evt.device_type.name=='CUDA':
            events.append((evt.name,evt.device_index,evt.time_range.start,evt.time_range.end))
    print(tag,len(events),Counter(e[0] for e in events).most_common(3))
    (STATE/'prof'/(tag+'.json')).write_text(json.dumps(events))
for tag, output in [('input',False),('out',True)]:
    trace_steps(tag,output)
memory()
