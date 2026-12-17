from pathlib import Path
import os
y=Path(os.environ['Y'])
for i in [1,2,3]:
 s=(y/'h2.cu').read_text()
 if i&1:
    s=s.replace('    for (int tile = split_id;', '''    bool current=ok;
    if(split_id+NUM_SPLITS<tile_end)address(split_id+NUM_SPLITS);
    for (int tile = split_id;''').replace('valid_smem[n]=ok;', 'valid_smem[n]=current;').replace('address(tile+NUM_SPLITS);','current=ok;')
    j=s.index('        // 3. online',s.index('current=ok;'))
    s=s[:j]+'''        if(tile+2*NUM_SPLITS<tile_end)address(tile+2*NUM_SPLITS);
'''+s[j:]
 if i&2:s=s.replace('max(tok,0) / PAGE_SIZE','max(tok,0) / 2304').replace('max(tok,0) % PAGE_SIZE','max(tok,0) % 2304')
 (y/f'a{i}.cu').write_text(s)
