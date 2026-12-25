// SPDX-License-Identifier: GPL-3.0-or-later
// Standalone Step 26 harness. No JMS object files, FFT, detector or GUI.
#define NOMINMAX
#include <cuda_runtime.h>
#include <cuComplex.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstdint>
#include "kernels26.cuh"
void j23start();
void j23stop();
using C=cuComplex;
using V=std::vector<C>;
using Clock=std::chrono::steady_clock;
static_assert(sizeof(C)==8,"complex64");
constexpr unsigned PAD=1024;
constexpr float SCALE=0.999755859375f;
static bool changed=false;
static unsigned long long launches=0;
static std::ofstream rows;
static void check(bool condition,const char *why){if(!condition)throw std::runtime_error(why);}
static void checkgpu(cudaError_t e,int line){
    if(e!=cudaSuccess)throw std::runtime_error("CUDA line "+std::to_string(line)+" "+cudaGetErrorString(e));
}
#define CK(x) checkgpu((x),__LINE__)
static const char* name26(bool scaled){return scaled?"MulScaKernel":"MulKernel";}
static unsigned next26(unsigned& x){x^=x<<13;x^=x>>17;x^=x<<5;return x;}
static float value26(unsigned& x){return (int(next26(x)&65535u)-32768)*(1.0f/32768.0f);}
static void fill26(V& wave,V& factors,unsigned n) {
    unsigned x=0x3427f68du+n;
    for(unsigned i=0;i<n;i++){
        wave[i].x=value26(x);wave[i].y=value26(x);
    }
    for(size_t i=n;i<wave.size();i++)wave[i]=make_cuComplex(-123.25f,77.5f);
    for(auto& v:factors){
        // Signed, near-unit complex coefficients with exactly reproducible inputs.
        unsigned q=next26(x);
        float a=(q&8)?0.6f:0.3846153846153846f, b=(q&8)?0.8f:0.9230769230769231f;
        if(q&1)std::swap(a,b);
        v=make_cuComplex(q&2?-a:a,q&4?-b:b);
    }
}
static double oracle(const V& wave,const V& factors,const V& out,unsigned n,bool scaled){
    double peak=0,sc=scaled?double(SCALE):1.;
    for(unsigned i=0;i<n;i++){
        double a=factors[i].x,b=factors[i].y,x=wave[i].x,y=wave[i].y;
        double dx=std::abs(sc*(a*x-b*y)-double(out[i].x));
        double dy=std::abs(sc*(a*y+b*x)-double(out[i].y));
        check(std::isfinite(dx)&&std::isfinite(dy),"nonfinite reference");
        peak=std::max(peak,std::max(dx,dy));
    }
    return peak;
}
static std::vector<int> schedule(std::vector<int> blocks,int r){
    // Every candidate occurs once at each position in each direction.
    if(r%2)std::reverse(blocks.begin(),blocks.end());
    std::rotate(blocks.begin(),blocks.begin()+((r/2)%blocks.size()),blocks.end());
    return blocks;
}
static bool equal26(const V& a,const V& b,unsigned count){
    return std::memcmp(a.data(),b.data(),sizeof(C)*count)==0;
}
static void hosttest(){
    V w(51+PAD),x(51),ref(w.size());
    fill26(w,x,51);
    for(int k=0;k<2;k++){
        for(unsigned i=0;i<51;i++){
            double a=x[i].x,b=x[i].y,c=w[i].x,d=w[i].y,s=k?SCALE:1.0;
            ref[i]=make_cuComplex(float(s*(a*c-b*d)),float(s*(a*d+b*c)));
        }
        check(oracle(w,x,ref,51,k!=0)<3e-7,"oracle test");
        V copy=ref;check(equal26(copy,ref,51),"reference test");
        reinterpret_cast<unsigned char*>(copy.data())[51*sizeof(C)-1]^=1;
        check(!equal26(copy,ref,51),"last bit");
    }
    for(int n=5;n<=7;n++){
        std::vector<int> order(n),seen(n*n,0);for(int j=0;j<n;j++)order[j]=j;
        for(int i=0;i<2*n;i++){auto s=schedule(order,i);for(int j=0;j<n;j++)seen[j*n+s[j]]++;}
        for(int x0:seen)check(x0==2,"order test");
    }
    std::cout<<"HOST_ONLY PASS schedule oracle memcmp tail; GPU not run"<<std::endl;
}
struct DeviceArray {
    C* ptr=nullptr;
    explicit DeviceArray(size_t n){CK(cudaMalloc((void**)&ptr,n*sizeof(C)));}
    ~DeviceArray(){if(ptr)cudaFree(ptr);}
    DeviceArray(const DeviceArray&)=delete;
};
struct EventPair {
    cudaEvent_t start,stop;
    EventPair(){CK(cudaEventCreate(&start));CK(cudaEventCreate(&stop));}
    ~EventPair(){cudaEventDestroy(start);cudaEventDestroy(stop);}
};
static int getrec(bool sc,int &minimum,cudaFuncAttributes& att) {
    int block=0;
    if(sc){
        CK(cudaOccupancyMaxPotentialBlockSize(&minimum,&block,MulScaKernel));
        CK(cudaFuncGetAttributes(&att,MulScaKernel));
    }else{
        CK(cudaOccupancyMaxPotentialBlockSize(&minimum,&block,MulKernel));
        CK(cudaFuncGetAttributes(&att,MulKernel));
    }
    return block;
}
static void batch(bool sc,int b,unsigned n,C* wave,C* factors,unsigned stride,int banks,int reps){
    int grid=int((n+b-1)/b);
    for(int i=0;i<reps;i++){
        C* factor=factors+size_t(i%banks)*stride;
        // Match MultiplyC_d: output == in_2. The input arrays are otherwise disjoint.
        if(sc)MulScaKernel<<<grid,b>>>(wave,factor,wave,SCALE,n);
        else MulKernel<<<grid,b>>>(wave,factor,wave,n);
        CK(cudaGetLastError());
    }
    launches+=reps;
}
static void benchmark(int width,bool sc,const std::vector<int>& blocks,int base,bool trace){
    unsigned n=unsigned(width*width);
    int cycle=width==256?128:(width==1024?8:4);
    int iters=width==256?512:(width==1024?128:64);
    const size_t bytes=(n+PAD)*sizeof(C);
    V input(n+PAD),factors(size_t(n)*cycle+PAD),got(n+PAD),ref(n+PAD);
    fill26(input,factors,n);
    DeviceArray wave(n+PAD),init(n+PAD),coeff(factors.size());
    CK(cudaMemcpy(init.ptr,input.data(),bytes,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(coeff.ptr,factors.data(),factors.size()*sizeof(C),cudaMemcpyHostToDevice));
    EventPair e;
    auto run=[&](const char* phase,int r,int pos,int block,unsigned count,int banks,int reps,bool reference){
        CK(cudaMemcpy(wave.ptr,init.ptr,bytes,cudaMemcpyDeviceToDevice));
        CK(cudaDeviceSynchronize());
        unsigned long long first=launches;
        auto before=Clock::now();
        CK(cudaEventRecord(e.start));
        batch(sc,block,count,wave.ptr,coeff.ptr,n,banks,reps);
        CK(cudaEventRecord(e.stop));
        CK(cudaEventSynchronize(e.stop));
        auto after=Clock::now();
        float ms=0;
        CK(cudaEventElapsedTime(&ms,e.start,e.stop));
        double wall=std::chrono::duration<double,std::micro>(after-before).count();
        // All copies, verification and logging below are outside the measured interval.
        CK(cudaMemcpy(got.data(),wave.ptr,bytes,cudaMemcpyDeviceToHost));
        check(std::memcmp(&got[count],&input[count],(n+PAD-count)*sizeof(C))==0,"output overrun");
        double peak=-1;
        if(reference){
            ref=got;
            for(unsigned i=0;i<count;i++)check(std::isfinite(ref[i].x)&&std::isfinite(ref[i].y),"nonfinite chain");
            check(!equal26(input,ref,count),"unchanged array");
            if(reps==1){peak=oracle(input,factors,ref,count,sc);check(peak<=4e-7,"reference vs host double");}
        }
        int bad=0,at=-1;double maxd=0,norm=0,sum=0;
        if(!equal26(got,ref,count)){
            changed=true;
            for(unsigned i=0;i<count;i++){
                double a=got[i].x,b=got[i].y,x=ref[i].x,y=ref[i].y;
                check(std::isfinite(a)&&std::isfinite(b),"nonfinite candidate");
                if(std::memcmp(&got[i],&ref[i],sizeof(C))){if(at<0)at=(int)i;bad++;}
                maxd=std::max(maxd,std::max(std::abs(a-x),std::abs(b-y)));
                sum+=(a-x)*(a-x)+(b-y)*(b-y);norm+=x*x+y*y;
            }
        }
        rows<<name26(sc)<<','<<width<<','<<count<<','<<banks<<','<<phase<<','<<r<<','<<pos<<','<<block<<','
            <<first<<','<<reps<<','<<1000.0*ms/reps<<','<<wall/reps<<','<<bad<<','<<at<<','<<maxd<<','
            <<(norm>0?std::sqrt(sum/norm):0.0)<<','<<peak<<','<<count*sizeof(C)<<'\n';
        check(bool(rows),"write results");
    };
    for(unsigned count:{n,n-17u}){
        run("ref1",0,0,base,count,1,1,true);
        for(int b:blocks)run("check1",0,0,b,count,1,1,false);
    }
    for(int banks:{1,cycle}){
        std::cout<<name26(sc)<<" width="<<width<<" factors="<<banks<<" launches="<<iters<<std::endl;
        run("ref_chain",0,0,base,n,banks,iters,true);
        for(int b:blocks)run("warm",0,0,b,n,banks,iters,false);
        int rounds=trace?3:2*int(blocks.size());
        for(int r=0;r<rounds;r++){
            auto order=schedule(blocks,r);
            for(int p=0;p<int(order.size());p++)run("timed",r+1,p+1,order[p],n,banks,iters,false);
            rows.flush();
        }
    }
}
static void gpu(bool trace){
    int count=0;
    CK(cudaGetDeviceCount(&count));check(count==1,"one visible GPU required");
    CK(cudaSetDevice(0));
    cudaDeviceProp dev={};CK(cudaGetDeviceProperties(&dev,0));
    check(dev.major==8&&dev.minor==9&&std::strstr(dev.name,"RTX 4060 Laptop GPU"),"unexpected GPU");
    size_t free=0,capacity=0;CK(cudaMemGetInfo(&free,&capacity));
    check(free>=512ull*1024*1024,"less than 512 MiB free");
    int driver=0,runtime=0;
    CK(cudaDriverGetVersion(&driver));CK(cudaRuntimeGetVersion(&runtime));
    int minimum[2]={},rec[2]={};
    cudaFuncAttributes att[2]={};
    std::vector<int> blocks={64,128,256,512,1024};
    for(int k=0;k<2;k++){
        rec[k]=getrec(k!=0,minimum[k],att[k]);
        check(rec[k]>0&&rec[k]%dev.warpSize==0,"invalid recommendation");
        blocks.push_back(rec[k]);
    }
    std::sort(blocks.begin(),blocks.end());
    blocks.erase(std::unique(blocks.begin(),blocks.end()),blocks.end());
    unsigned length=1024*1024;int base=0,grid=0;
    CK(GetOptimizedMultStats(&length,&base,&grid));
    check(base==rec[1]&&grid==int((length+base-1)/base),"base mismatch");
    std::ofstream info("device.csv");
    info<<"model,sm,sm_count,warp,max_threads_sm,l2_bytes,free_bytes,total_bytes,driver,runtime,base,trace\n";
    info<<dev.name<<",89,"<<dev.multiProcessorCount<<','<<dev.warpSize<<','<<dev.maxThreadsPerMultiProcessor
        <<','<<dev.l2CacheSize<<','<<free<<','<<capacity<<','<<driver<<','<<runtime<<','<<base<<','<<(trace?1:0)<<'\n';
    info.close();check(bool(info),"device file");
    std::ofstream config("config.csv");
    config<<"kernel,recommended,min_grid,regs,static_shared,local_bytes,max_threads,binary,block,active_blocks_sm,occupancy_pct\n";
    for(int k=0;k<2;k++){
        std::cout<<name26(k!=0)<<" recommended="<<rec[k]<<" min_grid="<<minimum[k]<<" regs="<<att[k].numRegs<<std::endl;
        for(int b:blocks){
            check(b<=dev.maxThreadsPerBlock&&b<=att[k].maxThreadsPerBlock,"block not supported");
            int active=0;
            if(k)CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,MulScaKernel,b,0));
            else CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,MulKernel,b,0));
            check(active>0,"block infeasible");
            config<<name26(k!=0)<<','<<rec[k]<<','<<minimum[k]<<','<<att[k].numRegs<<','<<att[k].sharedSizeBytes<<','
                <<att[k].localSizeBytes<<','<<att[k].maxThreadsPerBlock<<','<<att[k].binaryVersion<<','<<b<<','
                <<active<<','<<100.0*active*b/dev.maxThreadsPerMultiProcessor<<'\n';
        }
    }
    config.close();check(bool(config),"config file");
    rows.open("measure.csv");rows<<std::setprecision(15);
    rows<<"kernel,width,elements,banks,phase,round,position,block,first,launches,event_us,wall_us,bad,first_bad,max_abs,rel_l2,oracle_max_abs,bytes\n";
    for(int width:{1024,1536,256})for(int k=0;k<2;k++)benchmark(width,k!=0,blocks,base,trace);
    rows.close();check(bool(rows),"close results");CK(cudaDeviceSynchronize());
    std::cout<<"JMS26 DONE launches="<<launches<<" byte_equal="<<(changed?0:1)<<std::endl;
}
int main(int argc,char** argv){
    try{
        check(argc==2,"use RUN_26.cmd");
        if(!std::strcmp(argv[1],"--selftest")){hosttest();return 0;}
        bool trace=!std::strcmp(argv[1],"--trace");
        check(trace||!std::strcmp(argv[1],"--native"),"invalid mode");
        if(trace)j23start();
        gpu(trace);
        if(trace)j23stop();
        return changed?3:0;
    }catch(const std::exception& e){std::cerr<<"JMS26 ERROR "<<e.what()<<std::endl;return 2;}
}
