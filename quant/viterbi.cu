#include <cuda_runtime.h>
#include <math.h>
__global__ void dp(const float2* __restrict__ x,const float2* __restrict__ lut,const float* __restrict__ norm,int* init,unsigned char *bp,int n,int t){
 int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;
 if(i>=n)return;
 float2 w[32];float b[32];
 #pragma unroll
 for(int a=0;a<32;a++){w[a]=lut[a*32+l]; b[a]=norm[a*32+l];}
 float d0=(init[i]==l?0:INFINITY),d1=(init[i]==l+32?0:INFINITY);
 for(int j=0;j<t;j++){
  float2 xy=x[i*t+j];
  float a0=INFINITY,a1=INFINITY; int z0=0,z1=0;
  #pragma unroll
  for(int k=0;k<16;k++){
   float from=k<8?d0:d1;
   float p0=__shfl_sync(0xffffffff,from,4*(k%8)+(l>>4));
   float p1=__shfl_sync(0xffffffff,from,4*(k%8)+(l>>4)+2);
   float s0=p0+fmaf(-2*xy.y,w[2*k].y,fmaf(-2*xy.x,w[2*k].x,b[2*k]));
   float s1=p1+fmaf(-2*xy.y,w[2*k+1].y,fmaf(-2*xy.x,w[2*k+1].x,b[2*k+1]));
   if(s0<a0){a0=s0;z0=k;}
   if(s1<a1){a1=s1;z1=k;}
  }
  d0=a0;d1=a1;
  bp[(j*n+i)*32+l]=z0|(z1<<4);
 }
 int end=d0<=d1?l:l+32;
 float best=fminf(d0,d1);
 for(int j=16;j>0;j>>=1){
  float alt=__shfl_down_sync(0xffffffff,best,j);
  int id=__shfl_down_sync(0xffffffff,end,j);
  if(alt<best||(alt==best&&id<end)){best=alt; end=id;}
 }
 if(!l)init[i]=end;
}
__global__ void back(unsigned char* bp,int* last,int* edges,int n,int t){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n)return;
 int s=last[i];
 for(int j=t-1;j>=0;j--){
  int k=(bp[(j*n+i)*32+(s&31)]>>((s>>5)*4))&15;
  edges[i*t+j]=k*64+s;
  s=k*4+(s>>4);
 }
}
extern "C" int encode(float2* x,float2* lut,float* norm,int* init,unsigned char* bp,int* edges,int n,int t,cudaStream_t stream){
 dp<<<(n+3)/4,128,0,stream>>>(x,lut,norm,init,bp,n,t);
 back<<<(n+127)/128,128,0,stream>>>(bp,init,edges,n,t);
 return cudaGetLastError();
}
