// Simulate immutable expert placement on full target verification windows.
// Histograms count selected routes, including subsequently rejected rows.
#include <cstdint>
#include <algorithm>
#include <array>
#include <numeric>
using namespace std;
constexpr int E=512;
extern "C" void simulate(int windows,int layers,int boost,int* init,const int* scores,
    const uint8_t* calls,const int* cap,int period,int decay,int* out){
    for(int l=0;l<layers;l++){
        array<int,E> score,hot,prior;
        array<int,64> missing;
        for(int i=0;i<E;i++){
            int p=l*E+i;
            prior[i]=score[i]=scores[p]*E+(511-i);
            hot[i]=init[p];
        }
        int count=accumulate(hot.begin(),hot.end(),0);
        if(count!=cap[l]){out[0]=-1;return;}
        for(int w=0;w<windows;w++){
            int n=0;
            auto call=calls+(w*layers+l)*E;
            if(w&&period&&w%period==0){
                for(int e=0;e<E;e++)score[e]=prior[e]+(((score[e]-prior[e])/E)>>decay)*E;
            }
            for(int e=0;e<E;e++)if(call[e]){
                score[e]+=call[e]*boost*E;
                if(!hot[e])missing[n++]=e;
            }
            out[w*layers+l]=n;
            for(int j=0;j<n;j++){
                int incoming=missing[j],victim=-1,best=score[incoming];
                for(int e=0;e<E;e++){
                    if(hot[e]&&!call[e]&&score[e]<best){
                        best=score[e];
                        victim=e;
                    }
                }
                if(victim>=0){hot[victim]=0;hot[incoming]=1;}
                if(victim>=0){init[l*E+victim]=0;init[l*E+incoming]=1;}
            }
        }
    }
}
