#pragma once
#include "common.hpp"
#include <cstdint>
struct DistributedOptions {
    int elements=262147,iterations=20,warmups=5;unsigned seed=8101;
    std::string rendezvous,output;
};
inline DistributedOptions parse_distributed(const std::vector<std::string>& args){
    DistributedOptions o;std::vector<std::string> seen;
    for(std::size_t i=0;i<args.size();i+=2){
        require(i+1<args.size(),"missing distributed option value");const auto& flag=args[i];const auto& value=args[i+1];
        require(std::find(seen.begin(),seen.end(),flag)==seen.end(),"duplicate distributed option");seen.push_back(flag);
        if(flag=="--elements")o.elements=positive(value.c_str(),16777216);
        else if(flag=="--iterations")o.iterations=positive(value.c_str(),1000);
        else if(flag=="--warmups")o.warmups=positive(value.c_str(),100);
        else if(flag=="--seed")o.seed=positive(value.c_str(),1000000000);
        else if(flag=="--rendezvous-dir")o.rendezvous=value;
        else if(flag=="--output-dir")o.output=value;
        else require(false,"unknown distributed option");
    }
    require(!o.rendezvous.empty()&&!o.output.empty(),"rendezvous/output directories required");return o;
}
inline float distributed_input(std::uint32_t index,int rank,unsigned seed){
    std::uint32_t x=index*1664525u+std::uint32_t(rank)*1013904223u+seed;
    x^=x>>13;x*=2246822519u;x^=x>>16;
    return (int(x&65535u)-32768)/65536.0f;
}
inline std::vector<float> distributed_reference(int count,int world,unsigned seed){
    require(count>0&&world>=2&&world<=8,"invalid distributed reference shape");std::vector<float> result(count,0);
    for(int rank=0;rank<world;++rank)for(int i=0;i<count;++i)result[i]+=distributed_input(i,rank,seed);
    return result;
}
inline std::string json_string(const std::string& value){
    std::string result="\"";
    for(unsigned char c:value){
        if(c=='"'||c=='\\'){result+='\\';result+=char(c);}
        else if(c<32)result+='?';else result+=char(c);
    }
    return result+'"';
}
