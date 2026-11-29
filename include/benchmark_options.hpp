#pragma once
#include "common.hpp"
struct BenchmarkOptions {
    int ranks=2,elements=262147,seed=200,iterations=20,warmups=5,order=1;
};
inline BenchmarkOptions parse_options(const std::vector<std::string>& args){
    BenchmarkOptions o;std::size_t i=0;
    if(!args.empty() && args[0].rfind("--",0)!=0){
        require(args.size()>=2,"expected GPUS ELEMENTS");
        o.ranks=positive(args[0].c_str(),16);o.elements=positive(args[1].c_str(),16777216);i=2;
    }
    std::vector<std::string> seen;
    while(i<args.size()){
        std::string flag=args[i++];require(i<args.size(),"missing value for "+flag);
        require(std::find(seen.begin(),seen.end(),flag)==seen.end(),"duplicate option "+flag);seen.push_back(flag);
        if(flag=="--seed")o.seed=positive(args[i].c_str(),1000000);
        else if(flag=="--iterations")o.iterations=positive(args[i].c_str(),10000);
        else if(flag=="--warmups")o.warmups=positive(args[i].c_str(),10000);
        else if(flag=="--order")o.order=positive(args[i].c_str(),2);
        else throw std::runtime_error("unknown option "+flag);
        ++i;
    }
    return o;
}
