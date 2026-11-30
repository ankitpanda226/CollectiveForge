#include "overlap.hpp"
int main(){try{
    auto o=parse_overlap({"2","17","257","31","--seed","19","--order","4"});
    require(o.ranks==2&&o.elements==17&&o.compute_elements==257&&o.rounds==31&&o.seed==19&&o.order==4,"parse");
    for(auto args:std::vector<std::vector<std::string>>{{"1","1","1","1"},{"2","0","1","1"},{"2","1"},{"--order","5"},{"--seed"},{"--other","2"}}){
        bool rejected=false;try{parse_overlap(args);}catch(const std::exception&){rejected=true;}require(rejected,"invalid options accepted");}
    for(int rank=0;rank<3;++rank)for(int rounds:{1,7,512}){
        auto ref=compute_reference(517,rounds,7203,rank);
        for(int i=0;i<517;++i){float x=compute_input(i,7203,rank);
            for(int j=0;j<rounds;++j)x=std::fma(x,0.999f,0.0001f);
            require(x==ref[i],"periodic oracle mismatch");}
    }
    require(compute_input(0,7203,0)!=compute_input(0,7203,1),"rank inputs identical");
    std::cout<<"Overlap options and periodic FMA oracle passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
