#include "reference.hpp"
#include "benchmark_options.hpp"
int main(){try{
    for(int ranks: {1,2,3,4,7})for(int count: {0,1,3,17,1003}){
        Ranks data;for(int r=0;r<ranks;++r)data.push_back(random_values(count,100+r));
        auto ref=sum_reference(data);for(const auto& rank:ring_allreduce(data))compare(rank,ref,1e-6f,1e-5f);
    }
    bool rejected=false;try{ring_allreduce({{1},{1,2}});}catch(const std::exception&){rejected=true;}
    require(rejected,"mismatched ranks accepted");
    auto options=parse_options({"2","16777216","--seed","123","--order","2","--iterations","3","--warmups","1"});
    require(options.ranks==2&&options.elements==16777216&&options.seed==123&&options.order==2&&options.iterations==3&&options.warmups==1,"benchmark options");
    for(const auto& args:std::vector<std::vector<std::string>>{{"2"},{"17","1"},{"2","0"},{"2","16777217"},{"--order","3"},{"--warmups","0"},{"--iterations","0"},{"--seed","1","--seed","2"},{"--bad","1"},{"--seed"}}){
        bool bad=false;try{parse_options(args);}catch(const std::exception&){bad=true;}require(bad,"invalid options accepted");
    }
    std::cout<<"CollectiveForge ring/options tests passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
