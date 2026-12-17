#!/bin/bash
set -euo pipefail
cd "$eng"
test -e STOP
cp "$lab/draft"/{tree7.so,d7.py,reduce75.py} .
echo 0 >draft_mode
echo 0 >draft_diag
printf '%s' '{"mode":"L","path":"/dev/shm","meter":false,"audit":false}' >active7.json
python3 - <<'PY'
from pathlib import Path
src=Path(".build/site/vllm/model_executor/layers/logits_processor.py")
t=src.read_text()
needle="k7log.take(logits,lm_head.shard_indices.org_vocab_start_index)"
assert t.count(needle)==1
src.write_text(t.replace(needle,needle[:-1]+',hidden_states)'))
src=Path('k7log.py')
t=src.read_text().replace('def take(logits,first):','def take(logits,first,hidden):').replace('    last=(logits,first//124160)','''    last=(logits,first//124160)
    if first==0:
        file=dest/'hidden.raw'
        if not file.exists() or file.stat().st_size<16*32768:
            assert hidden.shape==(8,2048) and hidden.dtype==torch.float16
            with file.open('ab') as fp:hidden.detach().contiguous().cpu().numpy().tofile(fp)''')
src.write_text(t)
PY
cmp rev2/cache_pool.py "$f9/rev2/cache_pool.py"
cmp profiles/512.json "$f9/profiles/512.json"
