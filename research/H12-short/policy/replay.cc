// CPU fixed-anchor reconstruction of H11K, including exact D3 history semantics.
// No persistence of raw tokens. All input and output buffers owned by caller.
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <cstring>

struct Entry { uint32_t key; int next,run; };
struct History {
    Entry tab[32768];
    int prev[8],seen;
    static uint32_t hash(uint32_t key,int t) {
        key=(key^(uint32_t(t)+1U))*16777619U;
        return key^(key>>16);
    }
    void learn(int t) {
        uint32_t key=2166136261U;
        for(int i=0;i<seen;i++){
            key=hash(key,prev[i]);
            if(i%2){
                auto& slot=tab[key%32768];
                int n=(slot.key==key && slot.next==t)?std::min(8,slot.run+1):1;
                slot={key,t,n};
            }
        }
        for(int i=7;i;i--)prev[i]=prev[i-1];
        prev[0]=t;seen=std::min(8,seen+1);
    }
};
struct Node {
    int parent,token,depth,ordinal,col,slot,num;
    bool side;
    float mass;
    float prob[16],value[16];
    int id[16];
    bool sub;
    int histmatch, run, predicted,bin;
    float gap, high, factor;
};
float sum16(const float *v){
    float tmp[16]; std::memcpy(tmp,v,sizeof(tmp));
    for(int s=8;s;s/=2) for(int i=0;i<s;i++)tmp[i]+=tmp[i+s];
    return tmp[0];
}
inline float clamp(float a,float lo,float hi){return std::max(lo,std::min(hi,a));}
extern "C" int replay(int N,const int* raw,const int* gold,const float* fit,
                      const float* opt,int* results,float* diagnostics) {
    History hist{};
    int last[248320]{};int totalwords=0;
    for(int t=0;t<N;t++){
        const int* ids=raw+t*2169;
        auto score=(const float*)(ids+112), uni=(const float*)(ids+1904);
        const int* actual=ids+2016,*input=ids+2152,*out=ids+2160;
        int n=ids[2168];
        if(n<1||n>8)return t+1;
        Node a[8]={};
        a[0].mass=1; a[0].token=input[0];
        int mismatches=0;
        for(int u=0;u<7;u++){
            Node& r=a[u];
            int d=r.depth,branch=r.side?1:0;
            uint32_t h=2166136261U;
            int pred=-1,cur=u;
            float z=0;
            constexpr float levels[]={.25f,1.1f,2.3f,3.5f};
            for(int j=0;j<std::min(8,d+hist.seen);j++){
                int tok=j<d?a[cur].token:hist.prev[j-d];
                if(j<d)cur=a[cur].parent;
                h=History::hash(h,tok);
                if(j%2){
                    auto& en=hist.tab[h%32768];
                    if(en.key==h&&en.run){
                        pred=en.next;z=levels[j/2]*(en.run>=2?1.65f:1.f);
                        r.histmatch=1+j;r.run=en.run;
                    }
                }
            }
            r.predicted=pred;
            float l[16],x[16],edge[16],high=-INFINITY;
            bool seen=false;
            for(int k=0;k<16;k++){
                int j=16*d+k;
                seen|=(r.id[k]=ids[j])==pred;
                edge[k]=score[(16*d+r.col)*16+k];
                float bonus=ids[j]==pred?1.5f*z*(branch?1.4f:1.f)*opt[0]:0.f;
                x[k]=edge[k]+bonus+opt[1]*(edge[k]-uni[j]);
                if(opt[17]!=1.f && last[ids[j]] && totalwords-last[ids[j]]<opt[18])x[k]+=opt[17]-1.f;
                if(opt[19]!=1.f && !last[ids[j]])x[k]+=opt[19]-1.f;
                if(opt[20]!=1.f && z<=.25f && ids[j]==pred)x[k]+=(opt[20]-1.f)*z;
                high=std::max(high,x[k]);
            }
            r.sub=!seen&&z>=opt[2]&&pred>=0;
            if(r.sub){
                float add=clamp(1.4f*z*opt[3]-4.f,-6.f,3.f);
                r.id[15]=pred;x[15]=high+add;high+=std::max(0.f,add);
            }
            float te=branch?1.35f:1.45f;
            float b0=fit[56+2*branch]+opt[4+branch], b1=fit[57+2*branch]+opt[6+branch];
            for(int k=0;k<16;k++){
                float res=(r.sub&&k==15)?0:edge[k]-uni[16*d+k];
                float norm=(x[k]-high)/te;
                l[k]=std::exp(norm);
                float y=std::fma(b0,norm,norm);
                r.prob[k]=std::exp(std::fma(b1,clamp(res,-2.f,2.f),y));
            }
            float den=sum16(l);
            r.bin=int(den<1.f/.35f)+int(den<1.f/.6f)+int(den<1.f/.85f);
            float total=sum16(r.prob);
            float factor=fit[d*8+branch*4+r.bin]*opt[8+branch]*opt[10+r.bin];
            if(d)factor*=opt[14];
            if(d==1)factor*=opt[21];
            if(d>=3)factor*=opt[22];
            if(branch && r.bin>=2)factor*=opt[23];
            if(!branch && r.bin>=2)factor*=opt[24];
            if(r.sub)factor*=opt[25];
            if(r.histmatch>=4)factor*=opt[15];
            r.factor=factor;
            for(int k=0;k<16;k++){
                r.value[k]=r.mass*factor*r.prob[k]/total;
                r.prob[k]/=total;
            }
            int q=-1,j=-1;
            float vmax=-1;
            for(int v=0;v<=u;v++)if(a[v].num<((v==0||opt[26]==1.f)?opt[16]:4))
                for(int k=0;k<16;k++)if(a[v].value[k]>vmax){vmax=a[v].value[k];q=v;j=k;}
            if(q<0)return -t-1;
            Node& child=a[u+1];
            child.mass=vmax;child.parent=q;child.slot=j;
            child.token=a[q].id[j];child.ordinal=a[q].num++;
            child.side=a[q].side||child.ordinal>0;
            child.col=a[q].sub&&j==15?0:j;
            child.depth=a[q].depth+1;
            a[q].value[j]=-1;
            auto truth=actual+(u+1)*16;
            mismatches+=truth[8]!=q||truth[9]!=child.depth||truth[10]!=child.token;
        }
        int u=0,accepted=0,eligible=0;
        for(int j=0;j<7 && u<7;j++){
            auto &r=a[u];
            int k=-1,child=-1;
            for(int i=0;i<16;i++)if(r.id[i]==gold[t*7+j])k=i;
            if(k>=0){
                eligible++;
                for(int v=u+1;v<8;v++)if(a[v].parent==u&&a[v].slot==k)child=v;
            }
            if(diagnostics){
                float *p=diagnostics+(7*t+j)*24;
                p[0]=r.num;p[1]=k;p[2]=child;p[3]=r.side;
                p[4]=r.factor;p[5]=r.mass;p[6]=r.bin;p[7]=r.histmatch;
                p[8]=r.run;p[9]=r.predicted==gold[t*7+j];p[10]=r.sub;
                int rank=k<0?16:0;float best=0,second=0,entropy=0;
                for(int i=0;i<16;i++){
                    if(k>=0&&r.prob[i]>r.prob[k])rank++;
                    if(r.prob[i]>best){second=best;best=r.prob[i];}
                    else second=std::max(second,r.prob[i]);
                    if(r.prob[i]>0)entropy-=r.prob[i]*std::log(r.prob[i]);
                }
                p[11]=rank;p[12]=best;p[13]=second;p[14]=entropy;p[15]=(k<0)?0:r.prob[k];
                for(int v=1;v<=7;v++){p[15+v]=a[v].mass;}p[23]=u;
            }
            if(child<0)break;
            accepted++;
            u=child;
        }
        results[3*t]=accepted;
        results[3*t+1]=mismatches;
        results[3*t+2]=eligible;
        if(!hist.seen){hist.learn(input[0]);last[input[0]]=++totalwords;}
        for(int j=0;j<n;j++){hist.learn(out[j]);if(out[j]>=0&&out[j]<248320)last[out[j]]=++totalwords;}
    }
    return 0;
}
