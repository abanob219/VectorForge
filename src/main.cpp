#include "vectorforge.hpp"
#include <charconv>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string_view>
using namespace vf;
struct Args {
 std::map<std::string,std::string> values;
 Args(int argc,char**argv,std::initializer_list<std::string_view> allowed){
  for(int i=2;i<argc;++i){
   std::string key=argv[i];require(std::find(allowed.begin(),allowed.end(),key)!=allowed.end(),"unrecognized option");
   require(!values.contains(key),"duplicate option");
   if(key=="--exact"){values[key]="true";continue;}
   require(i+1<argc,"missing option value");values[key]=argv[++i];
  }
 }
 std::string get(const std::string&k,const std::string&fallback="")const{auto i=values.find(k);return i==values.end()?fallback:i->second;}
 bool has(const std::string&k)const{return values.contains(k);}
 u32 integer(const std::string&k,u32 fallback)const{
   auto s=get(k,std::to_string(fallback));u32 x=0;auto [p,e]=std::from_chars(s.data(),s.data()+s.size(),x);require(e==std::errc()&&p==s.data()+s.size(),"invalid integer option");return x;
 }
 float real(const std::string&k,float fallback)const{auto s=get(k,std::to_string(fallback));float v;auto [p,e]=std::from_chars(s.data(),s.data()+s.size(),v);require(e==std::errc()&&p==s.data()+s.size()&&std::isfinite(v),"invalid real option");return v;}
 std::string mandatory(const std::string&k)const{auto v=get(k);require(!v.empty(),"missing required option");return v;}
};
Metric parse_metric(std::string s){require(s=="l2"||s=="cosine","metric must be l2 or cosine");return s=="l2"?Metric::l2:Metric::cosine;}
std::vector<float>parse_vector(std::string s){require(s.size()<=32768,"query text exceeds limit");std::vector<float> v;
 std::size_t off=0;while(off<=s.size()){auto pos=s.find(',',off);if(pos==std::string::npos)pos=s.size();auto q=s.substr(off,pos-off);
  float x;auto [ptr,ec]=std::from_chars(q.data(),q.data()+q.size(),x);require(ec==std::errc()&&ptr==q.data()+q.size(),"invalid query vector value");v.push_back(x);require(v.size()<=MAX_DIMS,"query exceeds dimension limit");if(pos==s.size())break;off=pos+1;}
 valid_vector(v);return v;
}
struct Config { u32 rows=12000,dims=48,centroids=48,clusters=24,seed=42,it=8;Metric metric=Metric::cosine;float spread=3.5f,noise=1.35f; };
Config config(const Args&a){Config c;c.rows=a.integer("--rows",c.rows);c.dims=a.integer("--dims",c.dims);c.centroids=a.integer("--centroids",c.centroids);c.clusters=a.integer("--clusters",c.clusters);c.seed=a.integer("--seed",c.seed);c.it=a.integer("--iterations",c.it);c.metric=parse_metric(a.get("--metric","cosine"));c.spread=a.real("--spread",c.spread);c.noise=a.real("--noise",c.noise);shape(c.rows,c.dims);require(c.centroids>0&&c.centroids<=std::min(c.rows,MAX_CENTROIDS),"invalid centroid count");require(c.clusters>0&&c.clusters<=MAX_CENTROIDS,"invalid cluster count");require(c.it>=1&&c.it<=50,"invalid iterations");return c;}
double micros(auto start){return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();}
double quantile(std::vector<double> a,double q){std::sort(a.begin(),a.end());double x=(a.size()-1)*q;auto v=static_cast<std::size_t>(x);auto w=std::min(v+1,a.size()-1);return a[v]+(x-v)*(a[w]-a[v]);}
void info(std::ostream&o,const Index&i){o<<"{\"rows\":"<<i.data.n<<",\"dimension\":"<<i.data.d<<",\"centroids\":"<<i.c<<",\"metric\":\""<<metric_name(i.metric)<<"\",\"logical_payload_bytes\":"<<i.payload_bytes()<<",\"postings_min\":";auto [lo,hi]=std::minmax_element(i.postings.begin(),i.postings.end(),[](auto&a,auto&b){return a.size()<b.size();});o<<lo->size()<<",\"postings_max\":"<<hi->size()<<"}";}
void result(std::ostream&o,const Index&i,const SearchResult&r,bool exact,u32 p){o<<std::setprecision(10)<<"{\"metric\":\""<<metric_name(i.metric)<<"\",\"exact\":"<<(exact?"true":"false")<<",\"nprobe\":"<<p<<",\"visited\":"<<r.visited<<",\"scored\":"<<r.scored<<",\"hits\":[";for(std::size_t j=0;j<r.hits.size();++j){auto h=r.hits[j];if(j)o<<',';o<<"{\"id\":"<<h.id<<",\"tag\":"<<i.data.tags[h.id]<<",\"distance\":"<<h.dist<<"}";}o<<"]}";}
struct Bench {double rec=0,visit=0,score=0;std::vector<double>lat;};
void benchmark(const Args&a){
 auto c=config(a);u32 nq=a.integer("--queries",160),k=a.integer("--k",10);
 require(nq>=1&&nq<=1000&&k>=1&&k<=MAX_K,"invalid benchmark queries/k");
 require(double(c.rows)*c.dims*nq<=1.5e9,"requested benchmark work exceeds limit");
 Synthetic g(c.dims,c.clusters,c.seed,c.spread,c.noise);
 auto start=std::chrono::steady_clock::now();
 auto index=Index::train(g.generate(c.rows,0x8911),c.centroids,c.metric,c.seed,c.it);
 double train_ms=micros(start)/1000;
 auto queries=g.generate(nq,0x3a9d);
 std::vector<u32> probes{1};for(u32 p:{2u,4u,8u,16u,32u})if(p<c.centroids)probes.push_back(p);if(probes.back()!=c.centroids)probes.push_back(c.centroids);
 std::ostringstream o;o<<std::fixed<<std::setprecision(6);
 o<<"{\"schema_version\":1,\"synthetic\":true,\"metric\":\""<<metric_name(c.metric)<<"\",\"seed\":"<<c.seed<<",\"rows\":"<<c.rows<<",\"dimension\":"<<c.dims<<",\"centroids\":"<<c.centroids<<",\"latent_clusters\":"<<c.clusters<<",\"cluster_spread\":"<<c.spread<<",\"noise_sigma\":"<<c.noise<<",\"iterations\":"<<c.it<<",\"queries\":"<<nq<<",\"k\":"<<k<<",\"train_ms\":"<<train_ms<<",\"logical_payload_bytes\":"<<index.payload_bytes()<<",\"workloads\":[";
 for(bool filtered:{false,true}){
  if(filtered)o<<',';
  o<<"{\"filter\":\""<<(filtered?"tag equality (one of six)":"none")<<"\",\"results\":[";
  std::vector<SearchResult> truth;truth.reserve(nq);Bench exact;
  auto tag=[&](u32 q)->std::optional<u32>{if(filtered)return queries.tags[q];return {};};
  // Warm up paths once, then measure searches independently.
  (void) index.search(queries.row(0),k,c.centroids,tag(0),true);(void)index.search(queries.row(0),k,1,tag(0));
  for(u32 q=0;q<nq;++q){auto t=std::chrono::steady_clock::now();auto r=index.search(queries.row(q),k,c.centroids,tag(q),true);exact.lat.push_back(micros(t));exact.rec+=1;exact.visit+=r.visited;exact.score+=r.scored;truth.push_back(std::move(r));}
  auto print=[&](const Bench&b,u32 p,bool ex){o<<"{\"algorithm\":\""<<(ex?"exact":"ivf")<<"\",\"nprobe\":"<<p<<",\"recall_at_k\":"<<b.rec/nq<<",\"mean_visited\":"<<b.visit/nq<<",\"mean_scored\":"<<b.score/nq<<",\"p50_us\":"<<quantile(b.lat,.5)<<",\"p95_us\":"<<quantile(b.lat,.95)<<"}";};
  print(exact,c.centroids,true);
  for(u32 p:probes){Bench b;for(u32 q=0;q<nq;++q){auto t=std::chrono::steady_clock::now();auto r=index.search(queries.row(q),k,p,tag(q));b.lat.push_back(micros(t));b.rec+=recall(r,truth[q]);b.visit+=r.visited;b.score+=r.scored;}o<<',';print(b,p,false);}
  o<<"]}";
 }
 o<<"]}\n";if(a.has("--out")){std::ofstream f(a.mandatory("--out"));if(!f)throw std::runtime_error("cannot open benchmark output");f<<o.str();f.close();if(!f)throw std::runtime_error("benchmark write failed");}
 std::cout<<o.str();
}
void usage(){std::cout<<R"(VectorForge | educational C++20 IVF ANN index
  build --out FILE [--rows N --dims D --centroids C --clusters K --metric cosine|l2 --seed N --iterations N --spread F --noise F]
  inspect --index FILE
  query --index FILE (--vector X,Y,Z | --row ID) [--k N --probe N --tag N --exact]
  benchmark [--out FILE --rows N --dims D --centroids C --clusters K --metric cosine|l2 --seed N --iterations N --spread F --noise F --queries N --k N]
  help
All generated data are synthetic. L2 distance is squared. Tags are numeric labels.
Commands return JSON, errors write to stderr.)"<<"\n";}
int main(int argc,char**argv){
 try{if(argc<2){usage();return 2;}std::string cmd=argv[1];
 if(cmd=="help"){usage();return 0;}
 if(cmd=="build"){Args a(argc,argv,{"--out","--rows","--dims","--centroids","--clusters","--metric","--seed","--iterations","--spread","--noise"});auto path=a.mandatory("--out");auto c=config(a);Synthetic g(c.dims,c.clusters,c.seed,c.spread,c.noise);auto ix=Index::train(g.generate(c.rows,0x8911),c.centroids,c.metric,c.seed,c.it);save(ix,path);info(std::cout,ix);std::cout<<"\n";}
 else if(cmd=="inspect"){Args a(argc,argv,{"--index"});auto x=load(a.mandatory("--index"));info(std::cout,x);std::cout<<"\n";}
 else if(cmd=="query"){Args a(argc,argv,{"--index","--row","--vector","--k","--probe","--tag","--exact"});require(a.has("--row")!=a.has("--vector"),"choose exactly one --row or --vector");
  auto x=load(a.mandatory("--index"));std::vector<float>q;if(a.has("--row")){auto id=a.integer("--row",0);require(id<x.data.n,"row id out of bounds");auto r=x.data.row(id);q.assign(r.begin(),r.end());}else q=parse_vector(a.get("--vector"));
  auto probe=a.integer("--probe",std::min<u32>(4,x.c));require(!a.has("--exact")||!a.has("--probe"),"choose --exact or --probe");bool e=a.has("--exact");if(e)probe=x.c;
  std::optional<u32>tag;if(a.has("--tag"))tag=a.integer("--tag",0);result(std::cout,x,x.search(q,a.integer("--k",10),probe,tag,e),e,probe);std::cout<<"\n";
 }
 else if(cmd=="benchmark"){Args a(argc,argv,{"--out","--rows","--dims","--centroids","--clusters","--metric","--seed","--iterations","--spread","--noise","--queries","--k"});benchmark(a);}
 else{throw std::invalid_argument("unknown command");}
 return 0;
 }catch(const std::exception&e){std::cerr<<"VectorForge error: "<<e.what()<<"\n";return 2;}
}
