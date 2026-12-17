"""H11b. Retime K, so Q[t] and K[t+1] share the same bank without extra loads."""
from pathlib import Path
import os
s=(Path(os.environ['ROOT11'])/'qwen4-fp8-sm75-tp2/mixed75/h/h9/src/pipeline9.cu').read_text()
def replace(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
replace('  int next_checkpoint = checkpoint_interval;', '''  // Shift only the K source in the banks. Initialize K[0] once per sequence.
  // The carry is an unreduced, per-lane, eight-term FP32 dot product.
  float k_reg[rows_per_lane];
  float carry=0.f;
  if constexpr(stage_inputs) {
    if (seq_tokens>0) {
      const uint4 k0=*reinterpret_cast<const uint4*>(k_start+lane*rows_per_lane);
      const unsigned words[4]={k0.x,k0.y,k0.z,k0.w};
#pragma unroll
      for(int r=0;r<rows_per_lane;r++) {
        const float k=__half2float(__ushort_as_half(words[r/2]>>((r%2)*16)));
        k_reg[r]=k;
        carry+=state_shard[0][r]*k;
      }
    }
  }
  int next_checkpoint = checkpoint_interval;''')
replace('    float k_reg[rows_per_lane];','    float nextk[rows_per_lane];')
replace('k_start+token*k_stride_t+col','k_start+min(token+1,seq_tokens-1)*k_stride_t+col')
replace('''        k_reg[r] = __half2float(__ushort_as_half(k_words[r / 2] >> shift));
        kv_partial[0] += state_shard[0][r] * k_reg[r];
      }''','''        nextk[r] = __half2float(__ushort_as_half(k_words[r / 2] >> shift));
      }
      kv_partial[0]=carry;
      carry=0.f;''')
replace('        attn_partial[c] += new_state * q_reg[r];','''        attn_partial[c] += new_state * q_reg[r];
        if constexpr(stage_inputs) {
          carry += new_state * nextk[r];
          k_reg[r]=nextk[r];
        }''')
Path('pipeline12b.cu').write_text(s)
