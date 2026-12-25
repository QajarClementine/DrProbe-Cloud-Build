// Step 28. 2026-12-25. One active GPU worker and immutable resident coefficients.
// GPL-3.0-or-later
#pragma once
#include <chrono>
#include <cufftXt.h>
#include "ir28.h"
namespace {
using Clock28=std::chrono::steady_clock;
struct Slot28 {
    void *ld,*st;
    int nx,ny;
    cufftHandle h;
    size_t workspace;
};
struct Cache28 {
    Slot28 slots[8];
    unsigned count;
    int mode;
    unsigned long long executions,bytes,plan_us;
};
thread_local Cache28 cache28={};
int read28() {
    char v[32]={}; size_t n=0;
    if(getenv_s(&n,v,sizeof(v),"JMS28_MODE")) return -1;
    if(!n) return 0;
    return (n==2 && v[0]>='0' && v[0]<='3') ? v[0]-'0' : -1;
}
int fail28(const char* where,int code) {
    std::fprintf(stderr,"\nJMS28_FAIL op=%s code=%d plans=%u exec=%llu\n",where,code,cache28.count,cache28.executions);
    return 28;
}
int forward28(cufftComplex *wave,void *pgr,void *prop,int nx,int ny,int mode){
    if(!wave || !pgr || !prop || !jms24.active) return fail28("args",1);
    auto &c=cache28;
    c.mode=mode;
    void* ld=(mode&1)?pgr:nullptr;
    void* st=(mode&2)?prop:nullptr;
    unsigned i=0;
    for(;i<c.count;++i) {
        auto &s=c.slots[i];
        if (s.ld==ld && s.st==st && s.nx==nx && s.ny==ny) break;
    }
    if (i==8) return fail28("limit",8);
    auto &s=c.slots[i];
    if(i==c.count){
        auto t=Clock28::now();
        size_t avail=0,total=0;
        auto er=cudaMemGetInfo(&avail,&total);
        if (er!=cudaSuccess) return fail28("mem",er);
        if (avail<512ull*1024*1024+16ull*nx*ny) return fail28("reserve",1);
        s.ld=ld; s.st=st; s.nx=nx; s.ny=ny;
        auto r=cufftCreate(&s.h);
        if(r!=CUFFT_SUCCESS) return fail28("create",r);
        ++c.count;
        if(ld){
            r=cufftXtSetJITCallback(s.h,"jms28load",ir28ld,sizeof(ir28ld),CUFFT_CB_LD_COMPLEX,&s.ld);
            if(r!=CUFFT_SUCCESS) return fail28("load",r);
        }
        if(st){
            r=cufftXtSetJITCallback(s.h,"jms28store",ir28st,sizeof(ir28st),CUFFT_CB_ST_COMPLEX,&s.st);
            if(r!=CUFFT_SUCCESS) return fail28("store",r);
        }
        r=cufftMakePlan2d(s.h,ny,nx,CUFFT_C2C,&s.workspace);
        if(r!=CUFFT_SUCCESS) return fail28("plan",r);
        c.bytes+=s.workspace;
        c.plan_us+=std::chrono::duration_cast<std::chrono::microseconds>(Clock28::now()-t).count();
    }
    auto r=cufftExecC2C(s.h,wave,wave,CUFFT_FORWARD);
    if(r!=CUFFT_SUCCESS) return fail28("exec",r);
    ++c.executions;
    return jms24_sync_point()==cudaSuccess ? 0 : fail28("sync",1);
}
}
extern "C" int jms28_close(){
    auto &c=cache28;
    int rc=0;
    std::fprintf(stderr,"\nJMS28 mode=%d executions=%llu plans=%u plan_us=%llu workspace=%llu\n",
                 c.mode,c.executions,c.count,c.plan_us,c.bytes);
    for(unsigned i=0;i<c.count;++i) {
        auto r=cufftDestroy(c.slots[i].h);
        if(r!=CUFFT_SUCCESS) rc=fail28("destroy",r);
    }
    c=Cache28{};
    return rc;
}
