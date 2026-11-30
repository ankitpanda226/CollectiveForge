#pragma once
#include "common.hpp"

struct OverlapOptions {
    int ranks=2,elements=262147,compute_elements=65536,rounds=512;
    int iterations=20,warmups=5,order=1;
    unsigned seed=7201;
    std::string path="all";
};
inline OverlapOptions parse_overlap(const std::vector<std::string>& args){
    OverlapOptions o;std::vector<std::string> positional;
    for(std::size_t i=0;i<args.size();++i){
        const auto& a=args[i];
        if(a.rfind("--",0)==0){
            require(i+1<args.size(),"missing option value");const auto& v=args[++i];
            if(a=="--iterations")o.iterations=positive(v.c_str(),1000);
            else if(a=="--warmups")o.warmups=positive(v.c_str(),100);
            else if(a=="--order")o.order=positive(v.c_str(),4);
            else if(a=="--path"){o.path=v;require(v=="all"||v=="comm_only"||v=="compute_only"||v=="serial"||v=="concurrent","invalid path");}
            else if(a=="--seed")o.seed=positive(v.c_str(),1000000000);
            else require(false,"unknown option: "+a);
        }else positional.push_back(a);
    }
    require(positional.empty()||positional.size()==4,"expected ranks elements compute_elements rounds");
    if(!positional.empty()){
        o.ranks=positive(positional[0].c_str(),8);o.elements=positive(positional[1].c_str(),16777216);
        o.compute_elements=positive(positional[2].c_str(),1048576);o.rounds=positive(positional[3].c_str(),8192);
    }
    require(o.ranks>=2,"overlap experiment requires at least two ranks");return o;
}
inline float compute_input(int i,unsigned seed,int rank){
    return (int((unsigned(i%256)+seed%256+unsigned(rank)*37)%256)-128)/256.0f;
}
// CPU float FMA oracle; each input repeats every 256 elements, so only the
// independent 256-value pattern needs the recurrence evaluated in full.
inline std::vector<float> compute_reference(int count,int rounds,unsigned seed,int rank){
    std::vector<float> pattern(256),out(count);
    for(int i=0;i<256;++i){float x=compute_input(i,seed,rank);
        for(int j=0;j<rounds;++j)x=std::fma(x,0.999f,0.0001f);
        pattern[i]=x;
    }
    for(int i=0;i<count;++i)out[i]=pattern[i%256];return out;
}
