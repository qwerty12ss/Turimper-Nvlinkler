#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <cassert>
constexpr int NW=64, SLOT=32768, HEADER=4096, LAYER=44*1024*1024;
static char *sink=nullptr;
static int* cnt=nullptr;
#define CHECK(call) do{auto e=(call);if(e){fprintf(stderr,"capture %s %s\n",#call,cudaGetErrorString(e));return int(e);}}while(0)
extern "C" int initdump(const char* path){
 if(sink)return 0;
 int fd=open(path,O_RDWR|O_CREAT|O_EXCL,0600);if(fd<0){perror("open");return -1;}
 size_t size=40ull*LAYER;
 if(ftruncate(fd,size))return -2;
 void* host=mmap(nullptr,size,PROT_WRITE|PROT_READ,MAP_SHARED,fd,0);close(fd);if(host==MAP_FAILED)return -3;
 CHECK(cudaHostRegister(host,size,cudaHostRegisterMapped));
 CHECK(cudaHostGetDevicePointer((void**)&sink,host,0));
 CHECK(cudaMalloc(&cnt,40*sizeof(int)));CHECK(cudaMemset(cnt,0,160));
 return 0;
}
__device__ int group(int p){
 if(p>=65536-16&&p<65536+256)return 0;
 if(p>=131072-16&&p<131072+256)return 1;
 if(p>=262144-16&&p<262144+256)return 2;
 if(p>=524288-16&&p<524288+256)return 3;
 return -1;
}
__global__ void increment(int* count,int layer,const int *pos){
 int i=group(*pos);if(i>=0)count[10*i+layer]++;
}
__global__ void save(char* sink,const int *count,int layer,int rank,const uint4 *Q,const uint4 *K,const int *table,const int *V,const float *z,const uint4 *tail,const int *pos,const int *tree,int qh,int kb,int width,int pages){
 int p=*pos,i=group(p);if(i<0)return;
 int w=count[i*10+layer]-1;if(w<0||w>=NW)return;
 char *base=sink+size_t(i*10+layer)*LAYER;
 char *slot=base+HEADER+w*SLOT;
 int n=16384<<i,past=p/4;
 int id=blockDim.x*blockIdx.x+threadIdx.x,step=gridDim.x*blockDim.x;
 if(!id){
   ((int*)base)[0]=w+1;
   int *a=(int*)slot; a[0]=p;a[1]=rank;a[2]=layer;a[3]=width;a[4]=qh;a[5]=kb;a[6]=pages;a[7]=w;
 }
 if(id<8)((int*)slot)[8+id]=V[id];
 if(id<128)((int*)slot)[16+id]=tree[id];
 if(id<512)((uint4*)(slot+1024))[id]=Q[id/16*(qh/8)+id%16];
 if(id<128)((uint4*)(slot+9216))[id]=tail[id];
 for(int j=id;j<80*16;j+=step){
   int r=n-16+j/16;
   if(r<past){
    int pg=table[r/576];if((unsigned)pg<(unsigned)pages)((uint4*)(slot+11264))[j]=K[pg*(kb/8)+(r%576)*16+j%16];
   }
 }
 if(w)return;
 int total=min(n,past);
 auto *keys=(uint4*)(base+HEADER+NW*SLOT);
 auto *scores=(float*)(base+HEADER+NW*SLOT+131072*256);
 for(int j=id;j<total*16;j+=step){
  int row=j/16,page=row/576;
  if(rank>=0&&(page&1)!=rank)continue;
  int pg=table[page];if((unsigned)pg<(unsigned)pages)keys[j]=K[pg*(kb/8)+(row%576)*16+j%16];
 }
 for(int j=id;j<total*8;j+=step){
  int row=j%total,page=row/576;
  if(rank>=0&&(page&1)!=rank)continue;
  int r=rank<0?row:page/2*576+row%576;
  if(r<width)scores[j]=z[(j/total)*width+r];
 }
}
extern "C" int dump(int layer,int rank,const uint4*q,const uint4*k,const int*t,const int*v,const float*z,const uint4*tail,const int*pos,const int*tree,int qh,int kb,int width,int pages,cudaStream_t st){
 if(!sink||layer<0||layer>=10||qh%8||kb%8)return -4;
 increment<<<1,1,0,st>>>(cnt,layer,pos);
 save<<<768,256,0,st>>>(sink,cnt,layer,rank,q,k,t,v,z,tail,pos,tree,qh,kb,width,pages);
 return cudaPeekAtLastError();
}
