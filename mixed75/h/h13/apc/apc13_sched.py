"""SM75 H13 lab only. Called before assigning request.shared_prefix_boundary."""
from pathlib import Path
import json

root=Path(__file__).absolute().parent
def read(name):
    try:return (root/name).read_text().strip()
    except FileNotFoundError:return ''

def log(**fields):
    value=read('.apc13-current')
    if not value:return
    with (Path(value)/'scheduler.jsonl').open('a') as f:
        f.write(json.dumps(fields,separators=(',',':'))+'\n')

def capture(request,frontend_hashes):
    # Read once. Mode stays the same when the backend appends hashes on decode.
    mode=read('apc13-mode')
    request._apc13_mode=mode
    if mode=='2':
        # Recompute in the engine. A frontend cannot know our private scope.
        # Only the *first* MM-touched link in this chain gets an extra field.
        request._apc13_scope=tuple(
            (str(item.modality),item.identifier,int(item.mm_position.offset),int(item.mm_position.length))
            for item in request.mm_features
        )
        return None
    return frontend_hashes

def decide(scheduler,request,local,junction,mode):
    if mode in ('2','3') and junction and scheduler.need_mamba_block_aligned_split:
        # Keep natural chunk boundaries. Boundary 0 means no optional junction.
        # The mandatory final Mamba checkpoint and all real cache hits are intact.
        step=scheduler.max_num_scheduled_tokens
        threshold=scheduler.scheduler_config.long_prefill_token_threshold
        if threshold>0:step=min(step,threshold)
        if (scheduler.connector is None and step==4608 and scheduler.mamba_block_size==2304
            and request.num_computed_tokens==0 and local%step==0 and local<junction
            and junction<=request.num_prompt_tokens):
            aligned=(junction//step)*step
            return aligned if aligned>local else 0
        return junction
    # A and B have identical cached states up to 54*2304=124416.
    # Mask only a redundant, optional junction *inside* the image. Never
    # round up, never change the actual validated hit or any hash. If a
    # previous aligned state would need to be created, leave stock logic on.
    if mode!='1' or not junction or local<=0 or not scheduler.need_mamba_block_aligned_split:
        return junction
    if scheduler.connector is not None:
        return junction
    width=scheduler.mamba_block_size
    step=scheduler.max_num_scheduled_tokens
    threshold=scheduler.scheduler_config.long_prefill_token_threshold
    if threshold>0:step=min(step,threshold)
    if (step!=4608 or width!=2304 or
        local%step or not local<junction<local+step or
        junction>=request.num_prompt_tokens or request.num_computed_tokens!=0):
        return junction
    stop=junction if scheduler.mamba_shared_prefix_checkpoint else junction//width*width
    for item in request.mm_features or ():
        if getattr(item,'modality',None)!='image':continue
        pos=item.mm_position
        if local<=pos.offset<stop<pos.offset+pos.length and pos.offset//width*width==local:
            # local already exists, so there is no *new* junction to retain.
            return 0
    return junction

def filter_junction(scheduler,request,local,junction):
    mode=getattr(request,'_apc13_mode',None)
    if mode is None:mode=read('apc13-mode')
    selected=decide(scheduler,request,local,junction,mode)
    log(event='lookup',mode=mode,scoped=bool(getattr(request,'_apc13_scoped',False)),local=local,original=junction,selected=selected,
        width=scheduler.mamba_block_size,step=scheduler.max_num_scheduled_tokens,
        block=scheduler.block_size,partial=scheduler.mamba_shared_prefix_checkpoint,
        features=[(item.modality,item.mm_position.offset,item.mm_position.length)
                  for item in request.mm_features or ()])
    return selected

def grid(request,n):
    log(event='prefill',start=request.num_computed_tokens,length=n,
        junction=request.shared_prefix_boundary,total=request.num_prompt_tokens)
