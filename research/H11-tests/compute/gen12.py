"""Produce a local variant of H9's recurrent GDN. No device or model imports."""
from pathlib import Path
import os
s=(Path(os.environ['ROOT11'])/'qwen4-fp8-sm75-tp2/mixed75/h/h9/src/pipeline9.cu').read_text()
def replace(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
replace('  int next_checkpoint = checkpoint_interval;', '''  // H11: independent FP32 dot chains Q[t] and K[t+1] against the same updated state.
  // Never touch the next bank before its original CTA barrier.
  float carry=0.0F;
  int next_checkpoint = checkpoint_interval;''')
replace('    float kv_partial[COLS] = {};','''    float kv_partial[COLS] = {};
    uint4 lookahead = {};
    const bool ready = stage_inputs && ((t&3)!=3) && t+1 < seq_tokens;''')
replace('      const unsigned q_words[4] =', '''      if (ready) lookahead=key_tile[(slot+1)*WIDTH+lane];
      const unsigned q_words[4] =''')
replace('        kv_partial[0] += state_shard[0][r] * k_reg[r];','''        if ((t & 3)==0) kv_partial[0] += state_shard[0][r] * k_reg[r];''')
replace('      if (lane == 0) {\n        const int column = threadIdx.y * subgroups_per_warp + subgroup;','''      if ((t & 3)!=0)kv_partial[0]=carry;
      if (lane == 0) {
        const int column = threadIdx.y * subgroups_per_warp + subgroup;''')
replace('    float attn_partial[COLS];','''    const unsigned next_k[4]={lookahead.x,lookahead.y,lookahead.z,lookahead.w};
    carry=0.f;
    float attn_partial[COLS];''')
replace('        attn_partial[c] += new_state * q_reg[r];','''        attn_partial[c] += new_state * q_reg[r];
        if constexpr(stage_inputs){
          const float kn=__half2float(__ushort_as_half(next_k[r/2]>>((r%2)*16)));
          carry += new_state * kn;
        }''')
Path('pipeline12.cu').write_text(s)
