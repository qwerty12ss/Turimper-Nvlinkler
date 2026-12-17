"""Private H19 numerical feedback. Offsets count verifier outputs, excluding the prefill token."""
from struct import unpack_from
WINDOW=394*4
SIZE=4*WINDOW
def select(data,delivered):
    if len(data)!=SIZE or type(delivered) is not int or delivered<1:raise ValueError('bad feedback')
    end=delivered-1
    wins=sorted([(unpack_from('<ii',data,i),i) for i in range(0,SIZE,WINDOW) if unpack_from('<i',data,i+4)[0]])
    if not wins:raise ValueError('empty journal')
    prev=None
    for (offset,n),i in wins:
        if not 1<=n<=8 or offset<0 or (prev is not None and offset!=prev):raise ValueError('broken sequence')
        prev=offset+n
    for (offset,n),i in wins:
        if offset<=end<=offset+n:
            state=bytearray(data[i+8:i+520])
            for j in range(end-offset):
                pos=i+520+132*j
                action=unpack_from('<i',data,pos)[0]
                if action==-1:continue
                if action not in range(4):raise ValueError('unknown action')
                state[128*action:128*(action+1)]=data[pos+4:pos+132]
            return bytes(state),prev-end,len([1 for (o,k),_ in wins if o>=end]),offset+n-end
    raise ValueError('feedback outside journal')
