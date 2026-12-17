"""Place both shuffle trees next to each other; no change to reduction order."""
from pathlib import Path
src=Path('pipeline12b.cu').read_text()
def replace(a,b):
    global src
    assert src.count(a)==1,a
    src=src.replace(a,b)
replace('        carry+=state_shard[0][r]*k;\n      }','''        carry+=state_shard[0][r]*k;
      }
      carry=subgroup_sum_lane0(carry,WIDTH);''')
replace('const float kv_col = subgroup_sum_lane0(kv_partial[c], WIDTH);','''const float kv_col = stage_inputs ? kv_partial[c] : subgroup_sum_lane0(kv_partial[c], WIDTH);''')
replace('      attn_partial[c] = subgroup_sum_lane0(attn_partial[c], WIDTH);','''      if constexpr(stage_inputs) {
        // Scores of Q[t] and K[t+1] are independent. Pair their shuffles
        // while preserving lane width and the four dependency levels.
#pragma unroll
        for (int d=WIDTH/2;d>0;d>>=1) {
          float y=__shfl_down_sync(0xffffffffu,attn_partial[c],d,WIDTH);
          float z=__shfl_down_sync(0xffffffffu,carry,d,WIDTH);
          attn_partial[c]+=y;
          carry+=z;
        }
      } else {
        attn_partial[c]=subgroup_sum_lane0(attn_partial[c],WIDTH);
      }''')
Path('pipeline12c.cu').write_text(src)
