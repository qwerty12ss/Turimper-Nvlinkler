from pathlib import Path
src=Path(__file__).resolve().parents[2]/'decode/permute.cuh'
s=src.read_text().split('template <bool down')[1]
s=('template <bool down'+s).replace(', bool permute','').replace('panel_expert','single').replace('const U *scratch)', 'const U *scratch, int first)').replace('int j = blockIdx.y;', 'int j = blockIdx.y + first;').replace('if constexpr (permute)', 'if constexpr (true)')
Path(__file__).with_name('single.inc').write_text(s)
