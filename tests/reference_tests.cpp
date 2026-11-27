#include "reference.hpp"
int main(){try{
    for(int ranks: {1,2,3,4,7})for(int count: {0,1,3,17,1003}){
        Ranks data;for(int r=0;r<ranks;++r)data.push_back(random_values(count,100+r));
        auto ref=sum_reference(data);for(const auto& rank:ring_allreduce(data))compare(rank,ref,1e-6f,1e-5f);
    }
    bool rejected=false;try{ring_allreduce({{1},{1,2}});}catch(const std::exception&){rejected=true;}
    require(rejected,"mismatched ranks accepted");std::cout<<"CollectiveForge ring tests passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
