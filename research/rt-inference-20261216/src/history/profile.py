from pathlib import Path
src=Path('src/test-b.cu').read_text()
def repl(a,b):
 global src
 assert src.count(a)==1,a
 src=src.replace(a,b)
repl('using namespace std;','using namespace std;\n#include "profile.h"')
repl('Params *par; Params host;', 'Params *par,*flat; Params host;')
repl('p?256:64','p&&p!=flat?256:64')
repl('host=p;par=alloc(1,&p);','host=p;par=alloc(1,&p);auto dupe=p;dupe.lut=lut;flat=alloc(1,&dupe);')
repl('Params* param=alloc<Params>(1);','Params* param=alloc<Params>(2);')
repl('C(cudaMemcpy(u.param,&pr,sizeof(pr),cudaMemcpyHostToDevice));','C(cudaMemcpy(u.param,&pr,sizeof(pr),cudaMemcpyHostToDevice));pr.lut=rt.lut;C(cudaMemcpy(u.param+1,&pr,sizeof(pr),cudaMemcpyHostToDevice));')
repl("if(kind=='R'){O(optixLaunch(rt.pipe,b,(CUdeviceptr)u.param,","if(kind=='R'||kind=='Z'){O(optixLaunch(rt.pipe,b,(CUdeviceptr)(u.param+(kind=='Z')),")
repl("if(type=='R')rt.launch(st,n*64);","if(type=='R')rt.launch(st,n*64);if(type=='Z')rt.launch(st,n*64,rt.flat);")
repl('Trial t;t.init();','enableTrace();Trial t;t.init();')
src=src[:src.index(' vector<string> names=')]+''' vector<string> names={"fused","R1s","R1p","Z1p","R1d","Z1d","C1d","N1R","N1C","N1Z","NAR","NAC","NAZ","R4s","Z4s","C4s"};
  ofstream csv(out+".csv");
  csv<<"capture,name,start_ns,end_ns,stream,gx,gy,bx,by,registers,kernel\\n";
  for(string tag:{"jsonedit-0","diffedit-0","last-0"}){
    t.load(tag);
    t.w13(true);t.w2();C(cudaStreamSynchronize(t.a));
    auto truthAct=get(t.act,16384),truthSum=get(t.sum,16384);
    for(auto key:names){
      for(int j=0;j<4;j++)t.run(key);C(cudaStreamSynchronize(t.a));
      C(cudaMemsetAsync(t.act,255,32768,t.a));C(cudaMemsetAsync(t.sum,255,32768,t.a));
      C(cudaMemsetAsync(t.raw,255,65536,t.a));C(cudaStreamSynchronize(t.a));flushTrace(csv,tag,"");
      for(int j=0;j<32;j++)t.run(key);C(cudaStreamSynchronize(t.a));flushTrace(csv,tag,key);
      assert(!diffs(truthAct,get(t.act,16384))&&!diffs(truthSum,get(t.sum,16384)));
    }
  }
  cout<<"trace success"<<endl;CHECKPTI(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
  CHECKPTI(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMCPY));
}
'''
Path('src/profile.cu').write_text(src)
Path('src/shared.h').write_text(Path('src/shared-b.h').read_text().replace('const int* rows;', 'const int* rows; const unsigned short *lut;'))
r=Path('src/rays-b.cu').read_text().replace('  optixTraverse','  unsigned code;\n  if(params.lut)code=params.lut[v];else{\n  optixTraverse').replace('  unsigned code=', '  code=').replace('  if(params.test)', '  }\n  if(params.test)')
Path('src/profile-rays.cu').write_text(r)
