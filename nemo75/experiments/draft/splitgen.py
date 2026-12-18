from pathlib import Path
src=Path('decode/draft.cu').read_text()
src=src.replace('#include "tp_draft.cuh"','#include "split_draft.cuh"')
src=src.replace('#include "../sm75.cu"','#include "../../sm75.cu"')
a='nano_decode::apply(a.index,w->x'
assert a in src
src=src.replace(a,'if(flags&32)recent(a.index,w->x,w->mix,&u->pos,w->y);else '+a)
Path('experiments/draft/tmp_split.cu').write_text(src)
