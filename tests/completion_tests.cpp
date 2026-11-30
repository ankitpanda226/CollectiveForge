#include "distributed.hpp"
#include "overlap.hpp"
int main(){try{
    require(parse_overlap({"--path","concurrent"}).path=="concurrent","trace path parse");
    auto options=parse_distributed({"--rendezvous-dir","r","--output-dir","o","--elements","17"});require(options.elements==17,"distributed parse");
    bool rejected=false;try{parse_distributed({"--elements","17"});}catch(const std::exception&){rejected=true;}require(rejected,"missing directories accepted");
    for(int world:{2,4,8}){auto values=distributed_reference(1003,world,8103);
        for(int i=0;i<1003;++i){double expected=0;for(int rank=0;rank<world;++rank)expected+=distributed_input(i,rank,8103);
            require(values[i]==float(expected),"distributed oracle mismatch");}}
    require(json_string("a\"b") == "\"a\\\"b\"","JSON escaping");
    std::cout<<"Distributed reference/options and trace path contracts passed\n";
}catch(const std::exception& error){std::cerr<<error.what()<<"\n";return 1;}}
