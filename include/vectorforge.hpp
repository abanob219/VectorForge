#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <optional>
#include <queue>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace vf {
using u32=std::uint32_t;
constexpr u32 MAX_ROWS=100000, MAX_DIMS=512, MAX_CENTROIDS=256, MAX_K=1000;
constexpr std::size_t MAX_VALUES=20000000;
enum class Metric:u32 { l2=0, cosine=1 };
inline const char* metric_name(Metric m){return m==Metric::l2?"l2":"cosine";}
inline void require(bool b,const char* why){if(!b)throw std::invalid_argument(why);}
inline void shape(u32 n,u32 d){require(n>0&&n<=MAX_ROWS,"rows outside limits");require(d>0&&d<=MAX_DIMS,"dimension outside limits");require(std::size_t(n)*d<=MAX_VALUES,"vector payload exceeds 20M values");}
inline void valid_vector(std::span<const float> v){for(float x:v)require(std::isfinite(x)&&std::abs(x)<=1e12f,"non-finite or oversized vector component");}
inline void normalize(std::span<float> v){
 double norm=0;for(float x:v)norm+=double(x)*x;
 require(norm>1e-30&&std::isfinite(norm),"zero or invalid cosine vector");
 auto s=1/std::sqrt(norm);for(float& x:v)x=float(x*s);
}
inline double distance(std::span<const float>a,std::span<const float>b,Metric m){
 double total=0;
 if(m==Metric::l2){for(std::size_t i=0;i<a.size();++i){double x=double(a[i])-b[i];total+=x*x;}}
 else {for(std::size_t i=0;i<a.size();++i)total+=double(a[i])*b[i];total=std::clamp(1-total,0.0,2.0);}
 return total;
}
struct Dataset { u32 n=0,d=0;std::vector<float> values;std::vector<u32> tags;
 std::span<const float> row(u32 i)const{return {values.data()+std::size_t(i)*d,d};}
};
struct Hit { u32 id;double dist;friend bool operator<(const Hit&a,const Hit&b){return a.dist<b.dist||(a.dist==b.dist&&a.id<b.id);} };
struct SearchResult {std::vector<Hit> hits;u32 visited=0,scored=0;};
struct Index {
 Metric metric=Metric::l2;
 Dataset data;
 u32 c=0;
 std::vector<float> centers;
 std::vector<u32> assignment;
 std::vector<std::vector<u32>> postings;
 std::span<const float> center(u32 i)const{return {centers.data()+std::size_t(i)*data.d,data.d};}
 u32 nearest(std::span<const float>x)const{
  double best=std::numeric_limits<double>::infinity();u32 idx=0;
  for(u32 j=0;j<c;++j){double dist=distance(x,center(j),metric);if(dist<best){best=dist;idx=j;}}
  return idx;
 }
 void build_lists(){postings.assign(c,{});for(u32 i=0;i<data.n;++i){require(assignment[i]<c,"assignment out of range");postings[assignment[i]].push_back(i);}}
 static Index train(Dataset ds,u32 c,Metric m,u32 seed,u32 iterations=8){
  shape(ds.n,ds.d);require(ds.values.size()==std::size_t(ds.n)*ds.d&&ds.tags.size()==ds.n,"inconsistent dataset shape");
  require(c>0&&c<=MAX_CENTROIDS&&c<=ds.n,"invalid centroid count");require(iterations>=1&&iterations<=50,"invalid iterations");
  require(m==Metric::l2||m==Metric::cosine,"invalid metric");
  const double sample_n=std::min<u32>(ds.n,std::max<u32>(2048,8*c));
  require((double(ds.n)+sample_n*(iterations+1))*ds.d*c<=1.2e9,"index build work exceeds limit");
  valid_vector(ds.values);
  Index x;x.metric=m;x.c=c;x.data=std::move(ds);const u32 d=x.data.d,n=x.data.n;
  if(m==Metric::cosine)for(u32 i=0;i<n;++i)normalize(std::span<float>(x.data.values.data()+std::size_t(i)*d,d));
  std::mt19937 rng(seed);std::vector<u32> sample(n);std::iota(sample.begin(),sample.end(),0);std::shuffle(sample.begin(),sample.end(),rng);
  sample.resize(std::min<u32>(n,std::max<u32>(2048,8*c)));
  x.centers.resize(std::size_t(c)*d);
  // Seeded, farthest-first initializer on a bounded training subset.
  std::vector<double> mind(sample.size(),std::numeric_limits<double>::infinity());
  u32 chosen=0;
  for(u32 j=0;j<c;++j){
   auto row=x.data.row(sample[chosen]);std::copy(row.begin(),row.end(),x.centers.begin()+std::size_t(j)*d);
   double far=-1;u32 next=0;
   for(u32 i=0;i<sample.size();++i){mind[i]=std::min(mind[i],distance(x.data.row(sample[i]),x.center(j),m));if(mind[i]>far){far=mind[i];next=i;}}
   chosen=next;
  }
  for(u32 it=0;it<iterations;++it){
   std::vector<double>sums(std::size_t(c)*d,0);std::vector<u32>counts(c,0);
   for(u32 i:sample){auto r=x.data.row(i);auto j=x.nearest(r);++counts[j];for(u32 k=0;k<d;++k)sums[std::size_t(j)*d+k]+=r[k];}
   for(u32 j=0;j<c;++j){auto out=std::span<float>(x.centers.data()+std::size_t(j)*d,d);
     if(!counts[j]){auto r=x.data.row(sample[rng()%sample.size()]);std::copy(r.begin(),r.end(),out.begin());}
     else{for(u32 k=0;k<d;++k)out[k]=float(sums[std::size_t(j)*d+k]/counts[j]);
       if(m==Metric::cosine){double norm=0;for(float v:out)norm+=double(v)*v;if(norm<1e-30){auto r=x.data.row(sample[rng()%sample.size()]);std::copy(r.begin(),r.end(),out.begin());}else normalize(out);}
     }
   }
  }
  x.assignment.resize(n);for(u32 i=0;i<n;++i)x.assignment[i]=x.nearest(x.data.row(i));x.build_lists();return x;
 }
 SearchResult search(std::span<const float> query,u32 k,u32 probe,std::optional<u32>tag={},bool exact=false)const{
  require(query.size()==data.d,"query dimension mismatch");require(k>=1&&k<=MAX_K,"k outside limits");
  require(exact||(probe>=1&&probe<=c),"probe outside centroid count");valid_vector(query);
  std::vector<float> q(query.begin(),query.end());if(metric==Metric::cosine)normalize(q);
  std::priority_queue<Hit> heap;SearchResult out;
  auto consider=[&](u32 i){++out.visited;if(tag&&data.tags[i]!=*tag)return;++out.scored;Hit h{i,distance(q,data.row(i),metric)};if(heap.size()<k)heap.push(h);else if(h<heap.top()){heap.pop();heap.push(h);}};
  if(exact){for(u32 i=0;i<data.n;++i)consider(i);}
  else {
   std::vector<Hit> order;order.reserve(c);for(u32 j=0;j<c;++j)order.push_back({j,distance(q,center(j),metric)});
   std::partial_sort(order.begin(),order.begin()+probe,order.end());
   for(u32 j=0;j<probe;++j)for(u32 i:postings[order[j].id])consider(i);
  }
  while(!heap.empty()){out.hits.push_back(heap.top());heap.pop();}std::reverse(out.hits.begin(),out.hits.end());return out;
 }
 // Logical payload bytes, excluding capacity, allocation and object overhead.
 std::size_t payload_bytes()const{return sizeof(float)*(data.values.size()+centers.size())+sizeof(u32)*(data.tags.size()+assignment.size()+data.n);}
};

// Portable little endian snapshot. FNV-1a checksum detects accidental corruption;
// this format is not authenticated and not a substitute for trusted files.
inline void append_u32(std::vector<std::uint8_t>&b,u32 x){for(int k=0;k<4;++k)b.push_back(std::uint8_t(x>>(k*8)));}
inline void append_float(std::vector<std::uint8_t>&b,float x){static_assert(sizeof(float)==4&&std::numeric_limits<float>::is_iec559);append_u32(b,std::bit_cast<u32>(x));}
inline std::uint64_t checksum(std::span<const std::uint8_t>b){std::uint64_t h=14695981039346656037ULL;for(auto x:b){h^=x;h*=1099511628211ULL;}return h;}
inline void save(const Index&x,const std::filesystem::path&path){
 std::vector<std::uint8_t>b{'V','F','I','V','F','0','0','1'};
 append_u32(b,1);append_u32(b,u32(x.metric));append_u32(b,x.data.n);append_u32(b,x.data.d);append_u32(b,x.c);
 for(float f:x.data.values)append_float(b,f);
 for(u32 t:x.data.tags)append_u32(b,t);
 for(float f:x.centers)append_float(b,f);
 for(u32 a:x.assignment)append_u32(b,a);
 auto h=checksum(b);for(unsigned k=0;k<8;++k)b.push_back(std::uint8_t(h>>(8*k)));
 std::ofstream o(path,std::ios::binary|std::ios::trunc);if(!o)throw std::runtime_error("cannot open snapshot for write");o.write(reinterpret_cast<const char*>(b.data()),static_cast<std::streamsize>(b.size()));o.close();if(!o)throw std::runtime_error("snapshot write failed");
}
inline Index load(const std::filesystem::path&p){
 std::error_code ec;auto sz=std::filesystem::file_size(p,ec);require(!ec&&sz>=36&&sz<=85000000,"invalid snapshot size");
 std::vector<std::uint8_t>b(static_cast<std::size_t>(sz));std::ifstream f(p,std::ios::binary);if(!f.read(reinterpret_cast<char*>(b.data()),static_cast<std::streamsize>(sz))||f.peek()!=EOF)throw std::runtime_error("snapshot read failed");
 constexpr std::array<std::uint8_t,8>magic={'V','F','I','V','F','0','0','1'};require(std::equal(magic.begin(),magic.end(),b.begin()),"invalid snapshot magic");
 std::uint64_t h=0;for(unsigned k=0;k<8;++k)h|=std::uint64_t(b[b.size()-8+k])<<(k*8);
 require(h==checksum(std::span<const std::uint8_t>(b.data(),b.size()-8)),"snapshot checksum mismatch");
 std::size_t off=8;auto get=[&](){require(off+4<=b.size()-8,"snapshot truncated");u32 x=0;for(unsigned k=0;k<4;++k)x|=u32(b[off++])<<(8*k);return x;};
 require(get()==1,"unsupported snapshot version");u32 m=get(),n=get(),d=get(),c=get();require(m<=1,"invalid metric");shape(n,d);require(c>=1&&c<=std::min(n,MAX_CENTROIDS),"invalid centroid count");
 const std::size_t expected=36+4*(std::size_t(n)*d+2*std::size_t(n)+std::size_t(c)*d);require(expected==sz,"snapshot size/shape mismatch");
 Index x;x.metric=Metric(m);x.c=c;x.data.n=n;x.data.d=d;x.data.values.resize(std::size_t(n)*d);x.data.tags.resize(n);x.centers.resize(std::size_t(c)*d);x.assignment.resize(n);
 for(float&v:x.data.values)v=std::bit_cast<float>(get());
 for(auto&t:x.data.tags)t=get();
 for(float&v:x.centers)v=std::bit_cast<float>(get());
 for(auto&a:x.assignment)a=get();
 require(off==b.size()-8,"snapshot trailing bytes");valid_vector(x.data.values);valid_vector(x.centers);
 if(x.metric==Metric::cosine){auto unit=[](std::span<const float>v){double n=0;for(auto a:v)n+=double(a)*a;require(std::abs(n-1)<1e-4,"non-unit cosine snapshot vector");};for(u32 i=0;i<n;++i)unit(x.data.row(i));for(u32 j=0;j<c;++j)unit(x.center(j));}
 x.build_lists();return x;
}

struct Synthetic {
 u32 dims,clusters,seed;float sigma;std::vector<float> latent;
 Synthetic(u32 d,u32 c,u32 s,float spread=3.5f,float noise=1.35f):dims(d),clusters(c),seed(s),sigma(noise){require(d>0&&d<=MAX_DIMS&&c>0&&c<=MAX_CENTROIDS,"invalid synthetic dimensions");require(std::isfinite(spread)&&spread>=.1f&&spread<=10.f&&std::isfinite(noise)&&noise>=.1f&&noise<=10.f,"synthetic spread/noise outside limits");std::mt19937 rng(s);std::normal_distribution<float>normal(0.f,spread);latent.resize(std::size_t(c)*d);for(float& a:latent)a=normal(rng);}
 Dataset generate(u32 n,u32 offset)const{
  shape(n,dims);std::mt19937 rng(seed^offset);std::normal_distribution<float> noise(0.f,sigma);
  Dataset out{n,dims,{},{}};out.values.resize(std::size_t(n)*dims);out.tags.resize(n);
  for(u32 i=0;i<n;++i){u32 cluster=rng()%clusters;out.tags[i]=rng()%6;for(u32 j=0;j<dims;++j)out.values[std::size_t(i)*dims+j]=latent[std::size_t(cluster)*dims+j]+noise(rng);}
  return out;
 }
};
inline double recall(const SearchResult&approx,const SearchResult&truth){
 if(truth.hits.empty())return 1;
 u32 found=0;
 for(const auto&h:approx.hits)if(std::any_of(truth.hits.begin(),truth.hits.end(),[&](const Hit&x){return x.id==h.id;}))++found;
 return double(found)/truth.hits.size();
}
}
