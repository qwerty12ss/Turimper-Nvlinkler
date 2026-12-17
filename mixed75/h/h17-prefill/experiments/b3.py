from pathlib import Path
src=Path('b2.cu').read_text().replace('carry+=__shfl_down_sync','carry+=__shfl_xor_sync').replace('f=__shfl_down_sync','f=__shfl_xor_sync').replace('delta=__shfl_sync(~0u,delta,0,16);','')
src=src.replace('if(tid<128) {','for(int u0=tid;u0<128;u0+=32*W){').replace('int u=tid/16','int u=u0/16')
src=src[:src.index('    case 142:')]+''.join(f'    case {w}{u}: LAUNCH({w},{u},false); break;\n' for w in (2,4,8) for u in (2,4,8))+src[src.index('    default:'):]
Path('b3.cu').write_text(src)
