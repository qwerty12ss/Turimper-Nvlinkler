from pathlib import Path
import hashlib
root=Path('../qwen4-35b-sm75-tp2-20261204/performance')
for name in ['tp2-window-1216','tp2-window19-aux-1216','tp2-H19-draft-1216','tp2-H12-round6-engine-1216']:
 assert hashlib.sha256((root/name/'qsa12.so').read_bytes()).hexdigest()=='4a784a29a57b0804168248e166aa95c71300fc176bec7166c9379bd188be748b'
src=Path('src/probe-v2.cu').read_text()
def repl(a,b):
 global src
 assert src.count(a)==1,a
 src=src.replace(a,b)
repl('#include "score.h"','''#include "score.h"
#include "tensor_mask.cuh"
using Fn=int(*)(const half*,const half*,const int*,const int*,float*,const half*,const int*,const int*,int,int,int,int,int,int,int,int,S);
Fn ref19;''')
repl('int blocks,n,ctx;', 'int blocks,n,ctx,pitch;bool shard;unsigned *tm;')
repl('blocks=n/64;assert','pitch=((n+575)/576)*576;shard=ctx!=128;blocks=n/64;assert')
repl('table[i]=i/2','table[i]=shard?i/2:i')
repl('out=alloc<float>(n*8);','out=alloc<float>(pitch*8);tm=alloc<unsigned>(blocks);')
repl('tree,n,512,128,576*128,576,0,0','tree,pitch,512,128,576*128,576,(shard?0:-1),0')
repl('  if(name=="base"){','''  if(name=="H19"){C(ref19(INPUT,19,st));return;}
  if(name=="TC"){prepare();TensorMask<<<(blocks+15)/16,128,0,st>>>(planes,meta,tm,blocks);
    if(shard)masked<true,4,1,1,1,1,2><<<(pitch/64)+2,128,0,st>>>(INPUT,meta,planes,tm);
    else masked<false,4,1,1,1,1,2><<<(pitch/64)+2,128,0,st>>>(INPUT,meta,planes,tm);
    return;}
  if(name=="base"){''')
# Keep both tail CTAs, and active history CTAs in the compact candidates. Skip padding in extra CTAs in TC.
src=src.replace('<<<(pitch/64)+2,128,0,st>>>','<<<blocks+2,128,0,st>>>')
import re
src=re.sub(r'((?:score11|masked)<true,[^;]*?<<<blocks\+2,128,0,st>>>\(INPUT[^;]*?;)',lambda m:'{if(shard)'+m[1]+'else '+m[1].replace('<true','<false')+'}' if 'tm)' not in m[1] else m[1],src)
repl('vector<int> top(','''vector<float> extract(Work &w){
 auto full=get(w.out,w.pitch*8);vector<float> flat(w.n*8);
 for(int i=0;i<8;i++)memcpy(flat.data()+w.n*i,full.data()+w.pitch*i,4*w.n);
 return flat;
}
vector<int> top(''')
repl('RT normal,fixed;', '''auto lib=dlopen("../qwen4-35b-sm75-tp2-20261204/performance/tp2-window19-aux-1216/qsa12.so",RTLD_NOW|RTLD_LOCAL);
 if(!lib){cerr<<dlerror()<<endl;return 9;}ref19=(Fn)dlsym(lib,"run12");assert(ref19);
 RT normal,fixed;''')
src=src.replace('"128flat","256flat"','"128Bflat","128Brandom","256flat","256random"')
repl('w.run("base");w.prepare();','w.run("H19");w.prepare();')
src=src.replace('get(w.out,w.n*8)','extract(w)').replace('255,w.n*8*4','255,w.pitch*8*4')
repl('  for(int rep=0;rep<2;rep++)for(auto name:names){','''  names={"H19","base","TC","inline","split","SBT","crop","cert","RT"};
  map<string,cudaGraphExec_t> graphs;
  vector<string> plain=names;
  for(string key:plain){
   if(key=="SBT"||key=="crop"||key=="cert"||key=="RT")continue;
   w.run(key);C(cudaStreamSynchronize(s));
   cudaGraph_t g;C(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));w.run(key);C(cudaStreamEndCapture(s,&g));
   C(cudaGraphInstantiate(&graphs["G"+key],g,0));C(cudaGraphDestroy(g));names.push_back("G"+key);
  }
  auto launch=[&](const string& name){if(name[0]=='G'){C(cudaGraphLaunch(graphs.at(name),s));}else w.run(name);};
  for(int rep=0;rep<2;rep++)for(auto name:names){''')
repl('   w.run(name);C(cudaStreamSynchronize(s));\n   auto pred','   launch(name);C(cudaStreamSynchronize(s));\n   auto pred')
repl('}else if(name=="base")fill(keep.begin(),keep.end(),1u);','''}else if(name=="base"||name=="Gbase"||name=="H19"||name=="GH19")fill(keep.begin(),keep.end(),1u);
   else if(name=="TC"||name=="GTC")keep=get(w.tm,w.blocks);''')
repl('j<12;j++)w.run(name);','j<12;j++)launch(name);')
repl('  csv.flush();','  csv.flush();for(auto& it:graphs)C(cudaGraphExecDestroy(it.second));')
Path('src/probe.cu').write_text(src)
