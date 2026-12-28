#include "vectorforge.hpp"
#include <iostream>
#include <stdexcept>
#include <fstream>
using namespace vf;
int checks=0;
void check(bool b,const char* message){++checks;if(!b)throw std::runtime_error(message);}
template<typename F>void rejects(F f,const char* m){bool threw=false;try{f();}catch(const std::exception&){threw=true;}check(threw,m);}
bool near(double a,double b,double eps=1e-6){return std::abs(a-b)<=eps;}
std::vector<u32> ids(const SearchResult&r){std::vector<u32>v;for(auto h:r.hits)v.push_back(h.id);return v;}
std::vector<std::uint8_t> bytes(std::filesystem::path p){std::ifstream f(p,std::ios::binary);return {std::istreambuf_iterator<char>(f),{}};}
void write(std::filesystem::path p,const std::vector<std::uint8_t>&b){std::ofstream f(p,std::ios::binary);f.write(reinterpret_cast<const char*>(b.data()),b.size());}
void rewrite_checksum(std::vector<std::uint8_t>&b){auto h=checksum(std::span<const std::uint8_t>(b.data(),b.size()-8));for(int k=0;k<8;++k)b[b.size()-8+k]=std::uint8_t(h>>(8*k));}
std::vector<u32> reference(const Dataset&d,const std::vector<float>&q,Metric metric,u32 k,std::optional<u32>tag){
 std::vector<std::pair<double,u32>>out;double qnorm=0;for(float v:q)qnorm+=double(v)*v;
 for(u32 i=0;i<d.n;++i){if(tag&&d.tags[i]!=*tag)continue;double dot=0,norm=0,sq=0;auto r=d.row(i);
  for(u32 j=0;j<d.d;++j){dot+=double(r[j])*q[j];norm+=double(r[j])*r[j];sq+=std::pow(double(r[j])-q[j],2);}
  double value=metric==Metric::l2?sq:1-dot/std::sqrt(norm*qnorm);out.emplace_back(value,i);}
 std::sort(out.begin(),out.end());std::vector<u32>result;for(u32 i=0;i<std::min<std::size_t>(k,out.size());++i)result.push_back(out[i].second);return result;
}
int main(){try{
 Dataset tiny{5,2,{1,0, -1,0, 0,1, 3,0, 0,-1},{1,1,2,2,3}};
 auto l2=Index::train(tiny,2,Metric::l2,7);
 auto r=l2.search(std::array<float,2>{1,0},5,2,{},true);
 check(ids(r)==std::vector<u32>({0,2,4,1,3}),"l2 distances or tie order");
 check(near(r.hits[1].dist,2),"squared l2");check(r.scored==5&&r.visited==5,"counts");
 auto filtered=l2.search(std::array<float,2>{1,0},5,2,2,true);
 check(ids(filtered)==std::vector<u32>({2,3}),"filter results");check(filtered.scored==2&&filtered.visited==5,"filter counts");
 check(l2.search(std::array<float,2>{1,0},5,2,100,true).hits.empty(),"empty filter");
 auto cos=Index::train(tiny,2,Metric::cosine,7);
 auto cr=cos.search(std::array<float,2>{2,0},5,2,{},true);
 check(ids(cr)==std::vector<u32>({0,3,2,4,1}),"cosine distance/tie");
 check(near(cr.hits.back().dist,2),"antipodal cosine distance");
 rejects([&]{cos.search(std::array<float,2>{0,0},5,2);},"zero cosine query");
 rejects([&]{cos.search(std::array<float,2>{1,std::numeric_limits<float>::quiet_NaN()},5,2);},"nan query");
 rejects([&]{cos.search(std::array<float,1>{1},5,2);},"query shape");
 rejects([&]{cos.search(std::array<float,2>{1,0},0,2);},"zero k");
 rejects([&]{cos.search(std::array<float,2>{1,0},5,3);},"invalid nprobe");
 rejects([&]{Index::train(Dataset{1,2,{0,0},{0}},1,Metric::cosine,1);},"zero cosine corpus row");
 rejects([&]{Index::train(Dataset{2,2,{1,2},{0}},1,Metric::l2,1);},"bad dataset shape");
 rejects([&]{Index::train(tiny,99,Metric::l2,1);},"bad centroids");
 auto deg=Index::train(Dataset{4,2,{1,1,1,1,1,1,1,1},{0,0,0,0}},4,Metric::cosine,0);
 check(ids(deg.search(std::array<float,2>{1,1},10,4))==std::vector<u32>({0,1,2,3}),"degenerate corpus stable ties");
 Synthetic g(16,8,77);auto ds=g.generate(500,123),qs=g.generate(30,321);
 for(auto m:{Metric::l2,Metric::cosine}){
  auto x=Index::train(ds,16,m,41);
  for(u32 i=0;i<qs.n;++i){
   std::vector<float>q(qs.row(i).begin(),qs.row(i).end());
   std::optional<u32>tag;if(i%2)tag=qs.tags[i];
   auto truth=x.search(q,10,16,tag,true);
   check(ids(truth)==reference(ds,q,m,10,tag),"independent exact reference");
   auto all=x.search(q,10,16,tag);
   check(ids(all)==ids(truth)&&all.scored==truth.scored,"all-probe equality");
   double prev=-1;
   for(auto n:{1u,2u,4u,8u,16u}){auto ar=x.search(q,10,n,tag);double re=recall(ar,truth);check(re>=prev-1e-12&&re<=1,"monotonic recall");prev=re;for(auto h:ar.hits){check(!tag||x.data.tags[h.id]==*tag,"filter applied");}}
  }
  auto file=std::filesystem::path("build")/(std::string(metric_name(m))+".vfi");
  auto again=std::filesystem::path("build")/(std::string(metric_name(m))+"-again.vfi");
  save(x,file);save(Index::train(ds,16,m,41),again);check(bytes(file)==bytes(again),"deterministic snapshot bytes");
  auto y=load(file);auto a=x.search(qs.row(0),10,4),b=y.search(qs.row(0),10,4);check(ids(a)==ids(b)&&a.visited==b.visited,"snapshot roundtrip");
  auto original=bytes(file);auto broken=original;broken[30]^=1;write(again,broken);rejects([&]{load(again);},"checksum corruption");
  broken=original;broken.pop_back();write(again,broken);rejects([&]{load(again);},"truncation");
  broken=original;broken[16]=0xff;broken[17]=0xff;broken[18]=0xff;broken[19]=0xff;rewrite_checksum(broken);write(again,broken);rejects([&]{load(again);},"forged oversized row count");
  broken=original;for(std::size_t j=broken.size()-12;j<broken.size()-8;++j)broken[j]=0xff;rewrite_checksum(broken);write(again,broken);rejects([&]{load(again);},"forged posting index");
  std::filesystem::remove(file);std::filesystem::remove(again);
 }
 std::cout<<"VectorForge: "<<checks<<" C++ checks passed\n";return 0;
 }catch(const std::exception&e){std::cerr<<"FAIL after "<<checks<<" checks: "<<e.what()<<"\n";return 1;}}
