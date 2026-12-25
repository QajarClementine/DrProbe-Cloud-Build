// SPDX-License-Identifier: GPL-3.0-or-later
// Operator replay for the fixed deterministic JMSBench1 test. Never used for timing.
#pragma once
#include <vector>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <cmath>
#include <complex>
#include <cstring>
#include <cstdlib>
#include <cstdio>
namespace j22 {
using F = std::complex<float>;
using D = std::complex<double>;
using Wave = std::vector<F>;
using Ref = std::vector<D>;
static void need(bool ok, const char* msg) { if(!ok) throw std::runtime_error(msg); }
static void test(int rc,const char* msg) { need(rc==0,msg); }
static bool active() {
    char* s=nullptr; size_t len=0;
    if (_dupenv_s(&s,&len,"JMS22_TRACE")!=0) return false;
    bool on=s && std::strcmp(s,"controlled-v1")==0;
    std::free(s); return on;
}
static double sq(const D& v){return v.real()*v.real()+v.imag()*v.imag();}
template<class A> static double energy(const A& a){
    double s=0; for(auto v:a)s+=sq(D(v));
    need(std::isfinite(s)&&s>0,"invalid norm"); return s;
}
static double distance(const Wave& x,const Wave& y){
    double s=0; for(size_t i=0;i<x.size();++i)s+=sq(D(x[i])-D(y[i]));
    return std::sqrt(s/energy(y));
}
static F rounded(D v){return F(float(v.real()),float(v.imag()));}
class Plan {
    DFTI_DESCRIPTOR_HANDLE desc=nullptr;
public:
    explicit Plan(int g){
        MKL_LONG shape[2]={g,g};
        need(!DftiCreateDescriptor(&desc,DFTI_DOUBLE,DFTI_COMPLEX,MKL_LONG(2),shape),"DFTI double init");
        need(!DftiCommitDescriptor(desc),"DFTI double commit");
    }
    ~Plan(){if(desc) DftiFreeDescriptor(&desc);}
    void run(Ref& a,int k){
        MKL_LONG rc=k==0 ? DftiComputeBackward(desc,a.data()) : DftiComputeForward(desc,a.data());
        need(!rc,"DFTI double execute");
    }
};
class Probe : public CJMultiSlice {
    bool withGPU=false;
    int n=0;
    std::vector<int> variant;
    std::ofstream tab;
    template<class A> double ring(const A& a){
        double s=0;
        for(int i=0;i<n;i++) if(m_h_det[0][i]!=0) s+=double(m_h_det[0][i])*sq(D(a[i]));
        need(std::isfinite(s)&&s>=0,"invalid ring");return s;
    }
    void copy(void* dst,const void* src,size_t size) {
        need(src && dst && cudaMemcpy(dst,src,size,cudaMemcpyDeviceToHost)==cudaSuccess,"device copy");
    }
    void identical(void* h,void* d,size_t bytes){
        std::vector<unsigned char> t(bytes);copy(t.data(),d,bytes);
        need(h && std::memcmp(h,t.data(),bytes)==0,"different coefficients");
    }
    void setup(bool useGPU) {
        withGPU=useGPU; n=m_nscx*m_nscy;
        need(m_nscx==m_nscy && (m_nscx==256||m_nscx==512||m_nscx==1024) && m_npgx==m_nscx && m_npgy==m_nscy,"unexpected grid");
        need(m_nobjslc==102 && m_nscslc==2 && m_nvarslc[0]==1 && m_nvarslc[1]==1 && m_ndetslc==1 && m_ndet==1 &&
             m_nprotype==0 && m_plasmonmc_flg==0 && !m_dif_descan_flg && m_jcpuco && m_h_det && m_h_det[0],"unsupported model");
        variant.assign(m_nobjslc,0);
        for(int i=0;i<m_nobjslc;i++) need(m_objslc[i]==i%2 && m_det_objslc[i]<0,"non-alternating slices or internal readout");
        need(m_det_objslc[m_nobjslc]==0,"missing exit");
        for(int i=0;i<2;i++) {
            auto t=GetPhaseGrating_h(i,variant.data()); auto p=GetPropagator_h(i);
            need(t&&p && p[0].real()==1.0f/n && p[0].imag()==0,"DC propagator normalization");
            if(withGPU) {
                identical(t,GetPhaseGrating_d(i,variant.data()),n*sizeof(F));
                identical(p,GetPropagator_d(i),n*sizeof(F));
            }
        }
        if(withGPU){
            identical(m_h_det[0],m_d_det,n*sizeof(float));
            if(m_detmask_len && m_detmask_len[0]>0 && m_h_detmask && m_h_detmask[0] && m_d_detmask)
                identical(m_h_detmask[0],m_d_detmask,m_detmask_len[0]*sizeof(int));
        }
        tab.open("trace22.csv",std::ios::trunc); need(tab.good(),"trace open");
        tab<<"grid,ix,iy,mode,z,ring64,power,log_ift,log_transmit,log_ft,log_propagate,read1,read5,wave_rel,entry_rel\n"<<std::setprecision(17);
    }
    void line(int x,int y,const std::string& name,int z,double a,double power,const double* logs,
              double read1=0,double read5=0,double wr=0,double er=0){
        tab<<m_nscx<<','<<x<<','<<y<<','<<name<<','<<z<<','<<a<<','<<power;
        for(int i=0;i<4;++i)tab<<','<<(logs?logs[i]:0.0);
        tab<<','<<read1<<','<<read5<<','<<wr<<','<<er<<std::endl;
        need(tab.good(),"trace write");
    }
    Wave native(int x,int y,bool gpu,double entry){
        Wave wave(n);
        float read1=0,read5=0;
        auto pass=[&](int acc,float wt){
            if(gpu) test(GPUMultislice(0,acc,wt),"GPUMultislice");
            else test(CPUMultislice(0,acc,wt,0),"CPUMultislice");
        };
        int side=gpu?_JMS_CODE_GPU:_JMS_CODE_CPU;
        pass(0,1.f);
        test(GetResult(side,_JMS_DETECT_INTEGRATED,&read1,0),"read one");
        test(gpu?m_jgpuco.GetDataC(wave.data()):m_jcpuco[0].GetDataC(wave.data()),"get exit");
        for(int k=0;k<5;k++)pass(k?1:0,1.f/5.f);
        test(GetResult(side,_JMS_DETECT_INTEGRATED,&read5,0),"read five");
        need(read1>0 && read5>0,"nonpositive readout");
        line(x,y,gpu?"nativeG":"nativeC",m_nobjslc,ring(wave),energy(wave),nullptr,read1,read5,0,entry);
        return wave;
    }
    static bool sample(int z){return z==1||z==2||z==8||z==16||z==32||z==64||z==102;}
    void replay(int x,int y,const std::string& mode,const Wave& start,Plan& plan,const Wave* check){
        const bool full=mode=="DDDD";
        const bool blank=mode=="C0" || mode=="G0";
        const bool detail=mode=="CCCC"||mode=="GGGG"||full;
        Wave a=start; Ref hi(start.begin(),start.end());
        double before=energy(a),logs[4]={};
        for(int j=0;j<m_nobjslc;j++){
            for(int k=0;k<4;k++){
                bool transform=k==0||k==2;
                char op=blank?mode[0]:mode=="Gown"?'G':mode[k];
                F* fac=k==1?GetPhaseGrating_h(j,variant.data()):k==3?GetPropagator_h(j):nullptr;
                if(blank&&!transform){
                    if(k==3) for(auto& v:a)v*=1.f/n;
                } else if(full){
                    if(transform)plan.run(hi,k);
                    else for(int t=0;t<n;t++)hi[t]*=D(fac[t]);
                } else if(op=='D'){
                    if(transform){
                        for(int t=0;t<n;t++)hi[t]=D(a[t]);
                        plan.run(hi,k);
                        for(int t=0;t<n;t++)a[t]=rounded(hi[t]);
                    } else for(int t=0;t<n;t++)a[t]=rounded(D(a[t])*D(fac[t]));
                } else if(op=='C'){
                    auto& fft=m_jcpuco[0];
                    test(fft.SetDataC(a.data()),"cpu input");
                    test(k==0?fft.IFT():k==2?fft.FT():fft.MultiplyC(fac),"cpu op");
                    test(fft.GetDataC(a.data()),"cpu output");
                } else {
                    need(withGPU && op=='G',"unknown op");
                    test(m_jgpuco.SetDataC(a.data()),"gpu input");
                    test(k==0?m_jgpuco.IFT():k==2?m_jgpuco.FT():m_jgpuco.MultiplyC_d(
                        k==1?GetPhaseGrating_d(j,variant.data()):GetPropagator_d(j)),"gpu op");
                    test(m_jgpuco.GetDataC(a.data()),"gpu output");
                }
                if(detail || blank){
                    double after=full?energy(hi):energy(a);
                    double ratio=after/before;
                    if(transform)ratio/=double(n);
                    else if(k==3)ratio*=double(n)*n;
                    logs[k]+=std::log(ratio);before=after;
                }
            }
            if(sample(j+1) || detail){
                double power=full?energy(hi):energy(a);
                double ann=full?ring(hi):ring(a);
                double err=check && j+1==m_nobjslc ? distance(a,*check):0;
                line(x,y,mode,j+1,ann,power,(detail||blank)?logs:nullptr,0,0,err);
            }
        }
    }
public:
    int diagnose(bool gpu,float stepx,float stepy){
        try {
            setup(gpu);
            Plan plan(m_nscx);
            // Only scratch values from the synthetic benchmark, hashed then deleted.
            std::ofstream coeff("coeff22.bin",std::ios::binary|std::ios::trunc);
            for(int j=0;j<2;++j){
                coeff.write((const char*)GetPhaseGrating_h(j,variant.data()),n*sizeof(F));
                coeff.write((const char*)GetPropagator_h(j),n*sizeof(F));
            }
            coeff.write((const char*)m_h_det[0],n*sizeof(float));
            for(int site=0;site<2;site++){
                int x=site?3:0,y=site?2:0;
                test(OffsetIncomingWave(gpu?3:1,x*stepx,y*stepy,0,0),"offset");
                Wave a(m_h_wav,m_h_wav+n),ag(n),exitG;
                if(gpu)copy(ag.data(),m_d_wav,n*sizeof(F));
                coeff.write((const char*)a.data(),n*sizeof(F));
                auto exitC=native(x,y,false,0);
                if(gpu)exitG=native(x,y,true,distance(ag,a));
                line(x,y,"start",0,ring(a),energy(a),nullptr);
                replay(x,y,"CCCC",a,plan,&exitC);
                replay(x,y,"DDDD",a,plan,nullptr);
                if(site==0)for(auto m:{"DCDC","CDCD","C0"})replay(x,y,m,a,plan,nullptr);
                if(gpu){
                    replay(x,y,"GGGG",a,plan,&exitG);
                    if(site)replay(x,y,"Gown",ag,plan,&exitG);
                    for(auto m:{"GCGC","CGCG"})replay(x,y,m,a,plan,nullptr);
                    if(site==0)for(auto m:{"GCCC","CCGC","CGCC","CCCG","G0"})replay(x,y,m,a,plan,nullptr);
                }
            }
            coeff.close();need(!coeff.fail(),"coeff close");
            tab.close();need(!tab.fail(),"trace close");
            std::cout<<"JMS22 TRACE COMPLETE "<<m_nscx<<" "<<(gpu?"CPU+GPU":"CPU")<<std::endl;
            return 0;
        } catch(const std::exception& e){std::cerr<<"JMS22 TRACE ERROR "<<e.what()<<std::endl;return 922;}
    }
};
}
