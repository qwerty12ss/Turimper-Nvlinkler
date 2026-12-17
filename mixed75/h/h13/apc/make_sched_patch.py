"""Creates a diff only under this script's directory. Does not touch E."""
from pathlib import Path
import ast,difflib,sys
sub='.build/site/vllm/v1/core/sched/scheduler.py'
root=Path(sys.argv[1])
p=root/sub
old=p.read_text()
a='        return blocks, num_local, shared_prefix_boundary, False'
b='''        if connector is None and self.need_mamba_block_aligned_split and request.mm_features:
            from apc13_sched import filter_junction
            shared_prefix_boundary = filter_junction(
                self, request, num_local, shared_prefix_boundary
            )
'''+a
c='            request.num_computed_tokens += num_scheduled_token'
d='''            if request.num_computed_tokens < request.num_prompt_tokens and request.mm_features:
                from apc13_sched import grid
                grid(request, num_scheduled_token)
'''+c
assert old.count(a)==old.count(c)==1
new=old.replace(a,b).replace(c,d)
ast.parse(new)
Path(__file__).with_name('scheduler13.patch').write_text(''.join(difflib.unified_diff(
    old.splitlines(keepends=True),new.splitlines(keepends=True),'a/'+sub,'b/'+sub)))
changes={
'request.py':(
'        self.block_hashes: list[BlockHash] = gc_untrack(block_hashes or [])',
'''        if self.mm_features and block_hasher is not None and not resumable:
            from apc13_sched import capture as capture_apc13
            block_hashes = capture_apc13(self, block_hashes)
        self.block_hashes: list[BlockHash] = gc_untrack(block_hashes or [])'''),
'core/kv_cache_utils.py':(
'            # Compute the hash of the current block.',
'''            # Keep client salt, LoRA, embeddings, lookahead and existing MM keys.
            # Only fork the chain when this block first touches the MM sequence.
            scope13 = getattr(request, "_apc13_scope", ())
            if scope13:
                first13 = scope13[0][2]
                if (max(0, first13 - num_hash_lookahead_tokens) // hash_block_size
                        == start_token_idx // hash_block_size):
                    extra_keys = ("apc13-mm-v1", scope13, extra_keys)
                    request._apc13_scoped = True
            # Compute the hash of the current block.''')}
parts=[]
for subpath,(before,after) in changes.items():
    sub='.build/site/vllm/v1/'+subpath
    old=(root/sub).read_text()
    assert old.count(before)==1
    new=old.replace(before,after)
    ast.parse(new)
    parts.extend(difflib.unified_diff(old.splitlines(keepends=True),new.splitlines(keepends=True),'a/'+sub,'b/'+sub))
Path(__file__).with_name('scope13.patch').write_text(''.join(parts))
