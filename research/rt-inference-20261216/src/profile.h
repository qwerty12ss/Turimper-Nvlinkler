#include <cupti.h>
#include <mutex>
#define CHECKPTI(x) do{auto error=(x);if(error!=CUPTI_SUCCESS){const char* reason=nullptr;cuptiGetResultString(error,&reason);cerr<<"CUPTI "<<#x<<" "<<reason<<endl;exit(6);}}while(0)
struct Activity {
 uint64_t start,end;int stream;int gx,gy,bx,by,regs;string name;
};
mutex mx;
vector<Activity> recs;
static void CUPTIAPI request(uint8_t** buf,size_t* sz,size_t* lim){
 *sz=8<<20;*buf=(uint8_t*)malloc(*sz);*lim=0;
}
static void CUPTIAPI complete(CUcontext c,uint32_t stream,uint8_t* buf,size_t cap,size_t n){
 lock_guard<mutex> guard(mx);
 if(n){
  CUpti_Activity* r=nullptr;while(true){
   auto res=cuptiActivityGetNextRecord(buf,n,&r);
   if(res==CUPTI_ERROR_MAX_LIMIT_REACHED)break;
   CHECKPTI(res);
   if(r->kind==CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL||r->kind==CUPTI_ACTIVITY_KIND_KERNEL){
    auto k=(CUpti_ActivityKernel10*)r;
    recs.push_back({k->start,k->end,int(k->streamId),int(k->gridX),int(k->gridY),int(k->blockX),int(k->blockY),int(k->registersPerThread),k->name?k->name:"UNKNOWN"});
   }
   if(r->kind==CUPTI_ACTIVITY_KIND_MEMCPY){
    auto k=(CUpti_ActivityMemcpy6*)r;
    recs.push_back({k->start,k->end,int(k->streamId),0,0,0,0,0,"memcpy"+to_string(k->bytes)});
   }
  }
  size_t lost=0;CHECKPTI(cuptiActivityGetNumDroppedRecords(c,stream,&lost));if(lost){cerr<<"DROPPED "<<lost<<endl;exit(6);}
 }
 free(buf);
}
void enableTrace(){
 CHECKPTI(cuptiActivityRegisterCallbacks(request,complete));
 CHECKPTI(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
 CHECKPTI(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY));
}
void flushTrace(ofstream &csv,string tag,string key){
 CHECKPTI(cuptiActivityFlushAll(0));
 lock_guard<mutex> guard(mx);
 if(!key.empty()){
  sort(recs.begin(),recs.end(),[](auto&x,auto&y){return x.start<y.start;});
  for(auto &k:recs)csv<<tag<<","<<key<<","<<k.start<<","<<k.end<<","<<k.stream<<","<<k.gx<<","<<k.gy<<","<<k.bx<<","<<k.by<<","<<k.regs<<",\""<<k.name<<"\"\n";
  csv.flush();
 }
 recs.clear();
}
