from pathlib import Path
src=Path('src/test-a.cu').read_text()
def repl(a,b):
 global src
 assert src.count(a)==1,a
 src=src.replace(a,b)
repl('Params *par;','Params *par; Params host;')
repl('par=alloc(1,&p);','host=p;par=alloc(1,&p);')
repl('void load(string tag){','''struct Split {
  T* order=alloc<T>(64);
  int* rows=alloc<int>(64);
  Params* param=alloc<Params>(1);
  int early=0,late=0,nrow=0;
 };
 map<string,Split> plans;
 cudaGraphExec_t ctrl=nullptr;
 void load(string tag){''')
repl('  C(cudaMemcpy(tasks,ts.data()', '''  for(string label:{"N1","N4","NA","F1","F4","FA"}){
    auto &u=plans[label];auto copy=ts;
    bool nv=label[0]=='N';stable_partition(copy.begin(),copy.begin()+n,[&](T t){return (t.local4>=0)==nv;});
    int small=count_if(copy.begin(),copy.begin()+n,[](T t){return t.local4>=0;});
    u.early=(label[1]=='A'?small:label[1]-'0');u.late=n-u.early;vector<int> rows;
    for(int j=0;j<u.early;j++){
      assert((copy[j].local4>=0)==nv);
      uint64_t bits=copy[j].lo+(uint64_t(copy[j].hi)<<32);
      for(int k=0;k<64;k++)if((bits>>k)&1)rows.push_back(k);
    }
    sort(rows.begin(),rows.end());u.nrow=rows.size();
    auto pr=rt.host;pr.rows=u.rows;
    C(cudaMemcpy(u.order,copy.data(),64*sizeof(T),cudaMemcpyHostToDevice));
    C(cudaMemcpy(u.rows,rows.data(),u.nrow*sizeof(int),cudaMemcpyHostToDevice));
    C(cudaMemcpy(u.param,&pr,sizeof(pr),cudaMemcpyHostToDevice));
  }
  C(cudaMemcpy(tasks,ts.data()''')
repl('template<int M>void part(int start,int tiles){','template<int M>void part(int start,int tiles,S stream=nullptr,T* list=nullptr,int groups=64){')
repl('dim3(tiles,64),256,0,a>>>(tasks,cnt','dim3(tiles,groups),256,0,stream?stream:a>>>(list?list:tasks,cnt')
repl('struct Trial{','''__global__ void actrows(const half* raw,half* act,const int*rows){
 int col=threadIdx.x, row=rows[blockIdx.x];
 int dst=(col&~15)+((col>>1)&3)*4+2*((col>>3)&1)+(col&1);
 act[row*256+dst]=lab13::exact_activation<0>(raw[row*512+col],raw[row*512+col+256],nullptr);
}
struct Trial{''')
repl('   if(name=="fused")', '''   if(name=="graph"){C(cudaGraphLaunch(ctrl,a));return;}
   if(name=="ordered"){part<0>(0,4,a,plans["NA"].order);w2();return;}
   if(name=="reverse"){part<0>(0,4,a,plans["FA"].order);w2();return;}
   if(name[0]=='N'||name[0]=='F'){
     auto &u=plans.at(name.substr(0,2));char kind=name[2];
     fork();
     if(kind=='S')part<0>(0,4,b,u.order,u.early);
     else part<3>(0,4,b,u.order,u.early);
     part<0>(0,4,a,u.order+u.early,u.late);
     if(kind=='R'){O(optixLaunch(rt.pipe,b,(CUdeviceptr)u.param,sizeof(Params),&rt.sbt,256,u.nrow,1));}
     if(kind=='C'){actrows<<<u.nrow,256,0,b>>>((half*)raw,(half*)act,u.rows);C(cudaPeekAtLastError());}
     join();w2();return;
   }
   if(name.size()==3&&name[2]=='d'){
     int n=name[1]-'0';fork();
     if(name[0]=='S')part<0>(0,n,b);else part<3>(0,n,b);
     part<0>(n,4-n);
     activate(name[0],n,b);join();w2();return;
   }
   if(name=="fused")''')
src=src[:src.index(' vector<string> names=')]+''' vector<string> names={"fused","ordered","reverse","graph","R1p","R1s","actR","actC","actL","R4s"};
 for(string label:{"N1","N4","NA","F1","F4","FA","1","2"})for(char op:string("RCS")){
   if(label.size()==1)names.push_back(string(1,op)+label+"d");
   else names.push_back(label+op);
 }
 constexpr int inner=8;
 auto replay=[&](const string& key){for(int j=0;j<inner;j++)t.run(key);};
 '''+src[src.index('ofstream csv(out+'):]
src=src[:src.index('   if(graphs.empty()')]+'''   if(!t.ctrl){
    cudaGraph_t g;C(cudaStreamBeginCapture(t.a,cudaStreamCaptureModeThreadLocal));t.run("fused");
    C(cudaStreamEndCapture(t.a,&g));C(cudaGraphInstantiate(&t.ctrl,g,0));C(cudaGraphDestroy(g));
   }
   for(auto key:names)t.run(key);C(cudaStreamSynchronize(t.a));
   '''+src[src.index('for(int rep=0;rep<3;rep++)for(auto key:names)'):]
Path('src/test.cu').write_text(src)
