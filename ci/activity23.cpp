// SPDX-License-Identifier: GPL-3.0-or-later
// Only linked to the disposable JMSBench1 test harness, never to JMultiSliceLib.
#define NOMINMAX
#include <cupti.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <map>
#include <string>
#include <vector>
#include <malloc.h>
#include "records23.h"
#pragma comment(lib,"cupti.lib")
namespace {
using Tick = uint64_t;
struct Event {
    Tick start, end, bytes;
    unsigned int corr,stream,tag;
    char kind;
};
struct Storage {
    std::mutex lock;
    std::vector<Event> events;
    std::map<std::string,unsigned int> names;
    Tick dropped=0, overflow=0;
    int err=0;
    bool on=false;
};
Storage& state(){static Storage* s=new Storage;return *s;}
void logerror(const char* at,CUptiResult rc) {
    const char* why=nullptr;
    cuptiGetResultString(rc,&why);
    std::fprintf(stderr,"JMS23 CUPTI %s %d %s\n",at,int(rc),why?why:"");
}
unsigned int number(const char* title) {
    auto& names=state().names;
    auto it=names.find(title);
    if(it!=names.end())return it->second;
    unsigned int id=unsigned(names.size()+1); names.emplace(title,id); return id;
}
void add(char k,Tick a,Tick b,unsigned id,unsigned stream,Tick bytes,unsigned tag) {
    auto& s=state();
    if(s.events.size()>=2000000u){++s.overflow;return;}
    s.events.push_back({a,b,bytes,id,stream,tag,k});
}
void CUPTIAPI request(uint8_t** ptr,size_t* bytes,size_t* count) {
    *bytes=4u*1024u*1024u; *ptr=(uint8_t*)_aligned_malloc(*bytes,16);
    if(!*ptr)*bytes=0;
    *count=0;
}
void CUPTIAPI done(CUcontext ctx,uint32_t stream,uint8_t* buf,size_t,size_t len) {
    auto& s=state();
    size_t lost=0;
    CUptiResult getlost=cuptiActivityGetNumDroppedRecords(ctx,stream,&lost);
    std::lock_guard<std::mutex> hold(s.lock);
    s.dropped+=lost;
    if(getlost!=CUPTI_SUCCESS)s.err=int(getlost);
    CUpti_Activity* record=nullptr;
    while(len){
        auto rc=cuptiActivityGetNextRecord(buf,len,&record);
        if(rc==CUPTI_ERROR_MAX_LIMIT_REACHED)break;
        if(rc!=CUPTI_SUCCESS){s.err=int(rc);break;}
        switch(record->kind){
            case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL:
            case CUPTI_ACTIVITY_KIND_KERNEL:{
                auto k=reinterpret_cast<KRecord*>(record);
                add('K',k->start,k->end,k->correlationId,k->streamId,0,number(k->name?k->name:"unknown"));
                break;
            }
            case CUPTI_ACTIVITY_KIND_MEMCPY:{
                auto m=reinterpret_cast<MRecord*>(record);
                add('M',m->start,m->end,m->correlationId,m->streamId,m->bytes,unsigned(m->copyKind));break;
            }
            case CUPTI_ACTIVITY_KIND_MEMSET:{
                auto m=reinterpret_cast<SRecord*>(record);
                add('Z',m->start,m->end,m->correlationId,m->streamId,m->bytes,0);break;
            }
            case CUPTI_ACTIVITY_KIND_RUNTIME:{
                auto a=reinterpret_cast<CUpti_ActivityAPI*>(record);
                add('A',a->start,a->end,a->correlationId,a->threadId,0,unsigned(a->cbid));break;
            }
            default: break;
        }
    }
    _aligned_free(buf);
}
}
void j23mark(const char* name){
    auto& s=state();
    if(!s.on)return;
    Tick t=0; auto rc=cuptiGetTimestamp(&t);
    std::lock_guard<std::mutex> hold(s.lock);
    if(rc!=CUPTI_SUCCESS)s.err=int(rc);
    add('B',t,t,0,0,0,number(name));
}
void j23start(){
    char flag[32]={}; size_t n=0;
    if(getenv_s(&n,flag,sizeof(flag),"JMS23_PROFILE")!=0 || std::strcmp(flag,"activities-v1")!=0)return;
    auto& s=state();
    s.events.reserve(850000);
    uint32_t version=0;
    auto rc=cuptiGetVersion(&version);
    if(rc!=CUPTI_SUCCESS){logerror("version",rc);return;}
    std::printf("JMS23 CUPTI version %u\n",version);
    rc=cuptiActivityRegisterCallbacks(request,done);
    if(rc!=CUPTI_SUCCESS){logerror("register",rc);return;}
    for(auto k:{CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,CUPTI_ACTIVITY_KIND_MEMCPY,
                CUPTI_ACTIVITY_KIND_MEMSET,CUPTI_ACTIVITY_KIND_RUNTIME}) {
        rc=cuptiActivityEnable(k);
        if(rc!=CUPTI_SUCCESS){logerror("enable",rc);return;}
    }
    s.on=true;
    j23mark("main");
}
void j23stop(){
    auto& s=state();
    if(!s.on)return;
    j23mark("stop");s.on=false;
    auto rc=cuptiActivityFlushAll(0);
    if(rc!=CUPTI_SUCCESS){logerror("flush",rc);return;}
    for(auto k:{CUPTI_ACTIVITY_KIND_RUNTIME,CUPTI_ACTIVITY_KIND_MEMSET,
                CUPTI_ACTIVITY_KIND_MEMCPY,CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL}) {
        rc=cuptiActivityDisable(k);
        if(rc!=CUPTI_SUCCESS)logerror("disable",rc);
    }
    std::map<unsigned,std::string> api;
    std::vector<Event> data;std::map<std::string,unsigned> names;
    Tick lost=0,over=0; int err=0;
    {
      std::lock_guard<std::mutex> hold(s.lock);
      data.swap(s.events); names=s.names; lost=s.dropped; over=s.overflow;err=s.err;
    }
    for(const auto& e:data)if(e.kind=='A'&&!api.count(e.tag)){
        const char* name=nullptr;
        auto r=cuptiGetCallbackName(CUPTI_CB_DOMAIN_RUNTIME_API,(CUpti_CallbackId)e.tag,&name);
        api[e.tag]=(r==CUPTI_SUCCESS && name)?name:"unknown";
    }
    FILE* f=nullptr;
    if(fopen_s(&f,"activity23.tsv","wb")||!f)return;
    for(auto& a:names)std::fprintf(f,"N\t%u\t%s\n",a.second,a.first.c_str());
    for(auto& a:api)std::fprintf(f,"R\t%u\t%s\n",a.first,a.second.c_str());
    for(auto& e:data)std::fprintf(f,"%c\t%llu\t%llu\t%u\t%u\t%llu\t%u\n",e.kind,
        (unsigned long long)e.start,(unsigned long long)e.end,e.corr,e.stream,(unsigned long long)e.bytes,e.tag);
    std::fprintf(f,"E\t%zu\t%llu\t%llu\t%d\n",data.size(),(unsigned long long)lost,(unsigned long long)over,err);
    if(std::fclose(f)==0)std::printf("JMS23 exported %zu records\n",data.size());
}
