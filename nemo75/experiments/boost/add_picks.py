from pathlib import Path
import os,shutil
base=Path(os.environ.get("TURIMPER_STATE",Path.home()/'.local/state/nemo75'))/'sprint/next/decode'
shutil.copy(Path(__file__).with_name('decide.cuh'),base)
p=base/'window.cuh'
s=p.read_text()
a='#include "dual.cuh"'
assert s.count(a)==1
s=s.replace(a,a+'\n#include "decide.cuh"')
a='    CK(cudaStreamWaitEvent(main_s[1], end_ev[0]));'
assert s.count(a)==1
s=s.replace(a,a+'\n    pick75::run(W,out,in,buf[1]->wide,main_s[1]);')
s=s.replace('extern "C" const char *release_verify() {','''extern "C" const char *bind_picks(int *buffer) {
    try {
        clear_windows();
        use(1);
        pick75::cpu_ids=nullptr;
        if(buffer)CK(cudaHostGetDevicePointer((void**)&pick75::cpu_ids,buffer,0));
        use(0);
    } GUARD;
}
extern "C" const char *release_verify() {''')
s=s.replace('        capacity = 0;', '        pick75::cpu_ids=nullptr;\n        capacity = 0;')
p.write_text(s)
