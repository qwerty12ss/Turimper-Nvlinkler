// Fixed-anchor K7 tree reconstruction and a gradient on competing path log masses.
// H10 scores are carried through unchanged at delta=0. Only additional selector
// path scores are approximated as a float32 correction, with fixed raw candidates.
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <cstdlib>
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
    float prob[16],deriv[16],value[16];
    int id[16];
    bool sub;
};
float sum16(const float *v){
    float tmp[16]; std::memcpy(tmp,v,sizeof(tmp));
    for(int s=8;s;s/=2) for(int i=0;i<s;i++)tmp[i]+=tmp[i+s];
    return tmp[0];
}
inline float dot256(const float* a,const float*b) {
    float q[8]={};
    for(int k=0;k<256;k++)q[k%8]+=a[k]*b[k];
    float sum=0; for(float f:q)sum+=f; return sum;
}
extern "C" int replay(int N,const int* raw,const int* gold,const float* fit,
                      const float* P,const float* S,const float* delta,
                      int* results,float* grad,int train) {
    History hist{};
    for(int t=0;t<N;t++){
        const int* ids=raw+t*2169;
        auto score=(const float*)(ids+112), uni=(const float*)(ids+1904);
        const int* actual=ids+2016,*input=ids+2152,*out=ids+2160;
        int n=ids[2168];
        if(n<1||n>8)return t+1;
        Node a[8]={};
        a[0].mass=1;
        a[0].token=input[0];
        auto predecessor=[&](int u){
            int d=a[u].depth;
            return d?ids[16*(d-1)+a[u].col]:a[0].token;
        };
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
                    if(en.key==h&&en.run){pred=en.next;z=levels[j/2]*(en.run>=2?1.65f:1.f);}
                }
            }
            float l[16],x[16],edge[16],high=-INFINITY,tmp[256];
            bool seen=false;
            if(delta){
                auto p=P+predecessor(u)*256;
                auto v=delta+(7*t+d)*256;
                for(int j=0;j<256;j++)tmp[j]=p[j]*v[j];
            }
            for(int k=0;k<16;k++){
                int j=16*d+k;
                seen|=(r.id[k]=ids[j])==pred;
                edge[k]=score[(16*d+r.col)*16+k];
                if(delta)edge[k]+=dot256(tmp,S+256*ids[j]);
                float bonus=ids[j]==pred?1.5f*z*(branch?1.4f:1.f):0.f;
                x[k]=edge[k]+bonus-.2f*(edge[k]-uni[j]);
                high=std::max(high,x[k]);
            }
            r.sub=!seen&&z>=1.1f&&pred>=0;
            if(r.sub){
                float add=std::max(-6.f,std::min(3.f,1.4f*z-4.f));
                r.id[15]=pred;x[15]=high+add;high+=std::max(0.f,add);
            }
            float te=branch?1.35f:1.45f;
            float b0=fit[56+2*branch], b1=fit[57+2*branch];
            for(int k=0;k<16;k++){
                float res=(r.sub&&k==15)?0:edge[k]-uni[16*d+k];
                float norm=(x[k]-high)/te;
                l[k]=std::exp(norm);
                float y=std::fma(b0,norm,norm);
                r.prob[k]=std::exp(std::fma(b1,std::max(-2.f,std::min(2.f,res)),y));
                r.deriv[k]=r.sub&&k==15?0:(1.f+b0)*.8f/te+(std::abs(res)<2?b1:0);
            }
            float den=sum16(l);
            int bin=(den<1.f/.35f)+(den<1.f/.6f)+(den<1.f/.85f);
            float total=sum16(r.prob);
            for(int k=0;k<16;k++){
                r.value[k]=r.mass*fit[d*8+branch*4+bin]*r.prob[k]/total;
                r.prob[k]/=total;
            }
            int q=-1,j=-1;
            float vmax=-1;
            for(int v=0;v<=u;v++)if(a[v].num<4)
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
        auto back=[&](int u,int k,float w){
            while(u>=0){
                auto &r=a[u];
                auto p=P+predecessor(u)*256;
                auto g=grad+(t*7+r.depth)*256;
                float residual[256]={};
                for(int i=0;i<16;i++){
                    float f=w*((i==k)-r.prob[i])*r.deriv[i];
                    auto s=S+ids[16*r.depth+i]*256;
                    for(int j=0;j<256;j++)residual[j]+=f*s[j];
                }
                for(int j=0;j<256;j++)g[j]+=p[j]*residual[j];
                if(train==2)break; // local CE updates only the current row.
                k=r.slot;
                u=u?r.parent:-1;
            }
        };
        int u=0,accepted=0,eligible=0;
        for(int j=0;j<7 && u<7;j++){
            auto &r=a[u];
            int k=-1,child=-1;
            for(int i=0;i<16;i++)if(r.id[i]==gold[t*7+j])k=i;
            if(k<0)break;
            eligible++;
            for(int v=u+1;v<8;v++)if(a[v].parent==u&&a[v].slot==k)child=v;
            if(train){
                // Positive terms keep the accepted path. On a miss, compare
                // against the lowest-weight competing leaf or last sibling.
                // Discrete frontier, injection and bin assignments are frozen.
                if(train==2)back(u,k,1.f);
                else if(child<0){
                    int v=-1;
                    for(int i=1;i<8;i++){
                        if((r.num==4?a[i].parent==u:a[i].num==0&&i!=u)
                           && (v<0 || a[i].mass<a[v].mass))v=i;
                    }
                    if(v>=0){
                        float w=a[v].mass/std::max(1e-20f,a[v].mass+r.value[k]);
                        back(u,k,w+.10f);
                        back(a[v].parent,a[v].slot,-w);
                    }
                }else {
                    float alt=0;int q=-1,pos=-1;
                    for(int v=0;v<7;v++){
                        if(a[v].num==4&&v!=u)continue;
                        int y=v;
                        while(y&&y!=child)y=a[y].parent;
                        if(y==child)continue;
                        for(int i=0;i<16;i++)if(a[v].value[i]>alt){alt=a[v].value[i];q=v;pos=i;}
                    }
                    float w=alt/std::max(1.e-20f,alt+a[child].mass);
                    back(u,k,.1f+w);
                    if(q>=0)back(q,pos,-w);
                }
            }
            if(child<0)break;
            accepted++;
            u=child;
        }
        results[3*t]=accepted;
        results[3*t+1]=mismatches;
        results[3*t+2]=eligible;
        if(!hist.seen)hist.learn(input[0]);
        for(int j=0;j<n;j++)hist.learn(out[j]);
    }
    return 0;
}

