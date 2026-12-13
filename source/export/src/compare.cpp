#include "tool.h"
#include <cmath>
#include <cstring>
#include <algorithm>
#include <functional>
namespace fgt {
    static float f32(uint32_t bits) {
        float x;
        memcpy(&x,&bits,4);
        return x;
    }
    static double value(const unsigned char*p,const std::string&t) {
        if(t=="float32") {
            float x;
            memcpy(&x,p,4);
            return x;
        }
        uint16_t h;
        memcpy(&h,p,2);
        if(t=="bf16")return f32(uint32_t(h)<<16);
        uint32_t sign=uint32_t(h&0x8000)<<16,exp=(h>>10)&31,mant=h&1023;
        if(exp==0)return (h&0x8000?-1.:1.)*std::ldexp(double(mant),-24);
        if(exp==31)return f32(sign|0x7f800000|(mant<<13));
        return f32(sign|((exp+112)<<23)|(mant<<13));
    }
    YAML::Node compareTensor(const std::vector<unsigned char>&a,const std::vector<unsigned char>&b,const std::string&t,double atol,double rtol,bool exact) {
        require(atol>=0&&rtol>=0,"compare","Negative tolerance");
        YAML::Node r;
        r["pass"]=false;
        r["reference_bytes"]=a.size();
        r["candidate_bytes"]=b.size();
        if(a.size()!=b.size()) {
            r["reason"]="size mismatch";
            return r;
        }
        if(t!="float32"&&t!="bf16"&&t!="float16") {
            r["pass"]=a==b;
            r["exact"]=true;
            if(t=="uint8") {
                double sq=0,maxabs=0;
                size_t bad=0;
                for(size_t i=0;i<a.size();++i) {
                    double delta=double(a[i])-double(b[i]);
                    sq+=delta*delta;
                    maxabs=std::max(maxabs,std::abs(delta));
                    bad+=a[i]!=b[i];
                }
                r["elements"]=a.size();
                r["mismatches"]=bad;
                r["max_abs"]=maxabs;
                r["mse"]=a.empty()?0:sq/a.size();
                r["rmse"]=std::sqrt(r["mse"].as<double>());
            }
            return r;
        }
        size_t size=t=="float32"?4:2;
        require(a.size()%size==0,"compare","Incomplete floating element");
        size_t bad=0;
        double maxabs=0,maxrel=0,sq=0;
        for(size_t i=0;i<a.size();i+=size) {
            double x=value(a.data()+i,t),y=value(b.data()+i,t);
            if(!std::isfinite(x)||!std::isfinite(y)) {
                ++bad;
                continue;
            }
            double delta=std::abs(x-y),relative=delta/std::max(std::abs(x),1e-30);
            maxabs=std::max(maxabs,delta);
            maxrel=std::max(maxrel,relative);
            sq+=delta*delta;
            if(exact?std::memcmp(a.data()+i,b.data()+i,size)!=0:delta>atol+rtol*std::abs(x))++bad;
        }
        r["pass"]=bad==0;
        r["mismatches"]=bad;
        r["max_abs"]=maxabs;
        r["max_rel"]=maxrel;
        r["elements"]=a.size()/size;
        r["mse"]=a.empty()?0:sq/(a.size()/size);
        r["rmse"]=std::sqrt(r["mse"].as<double>());
        r["exact"]=exact;
        return r;
    }
    YAML::Node compareDetections(const Outputs&aa,const Outputs&bb,double threshold) {
        require(threshold>=0&&threshold<=1,"compare","Invalid IoU threshold");
        require(aa.count("boxes")&&aa.count("indices")&&aa.count("count"),"compare","Detection matching requires outputs boxes/indices/count");
        auto readI=[](const std::vector<unsigned char>&v,size_t i) {
            int32_t x;
            require((i+1)*4<=v.size(),"compare","NMS index out of range");
            memcpy(&x,v.data()+i*4,4);
            return x;
        };
        auto box=[&](const std::map<std::string,std::vector<unsigned char>>&frame,int idx) {
            require(idx>=0&&size_t(idx+1)*16<=frame.at("boxes").size(),"compare","NMS boxes index invalid");
            std::vector<float>r(4);
            memcpy(r.data(),frame.at("boxes").data()+idx*16,16);
            for(float x:r)require(std::isfinite(x),"compare","Nonfinite detection box");
            return r;
        };
        auto iou=[](const std::vector<float>&x,const std::vector<float>&y) {
            double ix=std::max(0.,double(std::min(x[0]+x[2]/2,y[0]+y[2]/2)-std::max(x[0]-x[2]/2,y[0]-y[2]/2)));
            double iy=std::max(0.,double(std::min(x[1]+x[3]/2,y[1]+y[3]/2)-std::max(x[1]-x[3]/2,y[1]-y[3]/2)));
            double inter=ix*iy,un=x[2]*x[3]+y[2]*y[3]-inter;
            return un>0?inter/un:0.;
        };
        int na=readI(aa.at("count"),0),nb=readI(bb.at("count"),0);
        require(na>=0&&nb>=0&&size_t(na)*8<=aa.at("indices").size()&&size_t(nb)*8<=bb.at("indices").size(),"compare","Invalid NMS count");
        std::vector<int>matched(nb,-1);
        std::vector<std::vector<int>>edges(na);
        for(int i=0;i<na;++i) {
            auto x=box(aa,readI(aa.at("indices"),2*i+1));
            for(int j=0;j<nb;++j)if(readI(aa.at("indices"),2*i)==readI(bb.at("indices"),2*j)&&iou(x,box(bb,readI(bb.at("indices"),2*j+1)))>=threshold)edges[i].push_back(j);
        }
        std::function<bool(int,std::vector<bool>&)> augment=[&](int i,std::vector<bool>&seen) {
            for(int j:edges[i])if(!seen[j]) {
                seen[j]=true;
                if(matched[j]<0||augment(matched[j],seen)) {
                    matched[j]=i;
                    return true;
                }
            }
            return false;
        };
        int matches=0;
        for(int i=0;i<na;++i) {
            std::vector<bool>seen(nb);
            matches+=augment(i,seen);
        }
        bool ok=na==nb&&matches==na;
        YAML::Node r;
        r["pass"]=ok;
        r["reference_count"]=na;
        r["candidate_count"]=nb;
        r["matched"]=matches;
        r["score_check"]="not available: current NMS output contract has no scores";
        return r;
    }
}
