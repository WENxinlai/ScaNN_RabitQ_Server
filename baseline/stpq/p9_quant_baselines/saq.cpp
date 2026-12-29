#include "index/ivf.hpp"
#include "scan.hpp"
using namespace saqlib;
using In=Eigen::Map<const FloatRowMat>;
using Row=Eigen::Map<const FloatVec>;
extern "C" int plan(int d,float b,float *v,int *pairs){
 QuantizeConfig cfg;cfg.avg_bits=b;
 SaqDataMaker maker(cfg,d);
 auto plans=maker.dynamic_programming(Row(v,d),b);
 int j=0;
 for(auto [k,u]:plans){pairs[j++]=k;pairs[j++]=u;}
 return j/2;
}
extern "C" IVF* init(int n,int d,float b,float *v){
 srand(1); QuantizeConfig cfg;cfg.avg_bits=b;
 auto ptr=new IVF(n,d,2000,cfg);
 ptr->set_variance(Row(v,d));
 return ptr;
}
extern "C" void build(IVF *idx,float *x,float *centers,PID *lab){
 idx->construct(In(x,idx->num_data(),idx->num_dim()),In(centers,2000,idx->num_dim()),lab,24,false);
}
extern "C" void inspect_saq(IVF *idx,uint64_t *o){
 for(auto &cl:idx->get_pclusters()){
   o[0]+=(cl.shortb_factors_fcnt_*4+cl.shortb_code_bytes_)*cl.num_blocks_;
   o[1]+=cl.longb_code_bytes_tot_;
   o[2]+=cl.num_vec_*cl.num_segments_*sizeof(ExFactor);
   o[3]+=cl.ids_.capacity()*sizeof(PID);
   for(auto &s:cl.segments_)o[4]+=s.centroid_.size()*4;
 }
 for(auto &b:idx->saq_data_->base_datas)o[5]+=b.rotator->get_P().size()*4;
}
void score(IVF *idx,const FloatVec &q,const int *need,float *dist) {
 SearcherConfig cfg;
 SaqCluEstimator<DistType::L2Sqr> est(*idx->get_saq_data(),cfg,q);
 for(int k=0;k<2000;k++)if(!need||need[k]){
   auto &cl=idx->get_pclusters()[k];
   if(!cl.num_vec_)continue;
   est.prepare(&cl);
   for(size_t i=0;i<cl.num_vec_;i++){
     if(!(i%32)){__m512 tmp[2];est.compFastDist(i/32,tmp);}
     dist[cl.ids()[i]]=est.compAccurateDist(i);
   }
 }
}
extern "C" float test_saq(IVF *idx,float *q){
 std::vector<std::pair<PID,float>> results;
 FloatVec query=Row(q,idx->num_dim());
 idx->estimate<DistType::L2Sqr>(query,2000,SearcherConfig{},results);
 std::vector<float> dist(idx->num_data());score(idx,query,nullptr,dist.data());
 float delta=0;
 if(results.size()!=dist.size())return -1;
 for(auto [id,r]:results){
   if(!std::isfinite(r)||!std::isfinite(dist[id]))return -2;
   delta=std::max(delta,std::abs(dist[id]-r));
 }
 return delta;
}
extern "C" void scan(IVF *idx,float *q,float *,SCANARGS){
 int d=idx->num_dim();
 batch(SCANVARS,[&](int j,const int *req,float *dst){score(idx,Row(q+j*d,d),req,dst);});
}
extern "C" void drop(IVF *idx){delete idx;}
// Diagnostic only. Re-run official per-cluster quantizer on identical inputs, check stored factors.
// CAQ midpoint code direction times the factor used by compAccurateDist.
extern "C" double recon(IVF *idx,float *x,float *cen,float *out){
 const int d=idx->num_dim();double maxerr=0;
 In X(x,idx->num_data(),d),C(cen,2000,d);
 Eigen::Map<FloatRowMat> result(out,idx->num_data(),d);
#pragma omp parallel for reduction(max:maxerr) schedule(dynamic,2)
 for(int k=0;k<2000;k++){
   auto &cl=idx->parallel_clusters_[k];
   if(!cl.num_vec_)continue;
   int start=0,seg=0;
   for(auto &b:idx->saq_data_->base_datas){
     int dim=b.num_dim_pad,bits=b.num_bits;
     auto &cs=cl.segments_[seg++];
     auto &P=b.rotator->get_P();
     FloatRowMat a(cl.num_vec_,dim);
     for(size_t j=0;j<cl.num_vec_;j++)a.row(j)=X.row(cl.ids()[j]).segment(start,dim);
     FloatRowMat z=(a*P).rowwise()-cs.centroid();
     CAQEncoder e(dim,bits,b.cfg);QuantBaseCode code;
     for(size_t j=0;j<cl.num_vec_;j++){
       if(!bits){z.row(j).setZero();continue;}
       if(bits==1){maxerr=1e9;continue;}
       e.encode_and_fac(z.row(j),code,nullptr);
       float scale=cs.long_factor(j).rescale;
       maxerr=std::max(maxerr,double(std::abs(scale-code.fac_rescale)));
       z.row(j)=((code.code.cast<float>().transpose().array()+0.5f)*(2.f/(1<<bits))-1.f)*scale;
     }
     a=(z*P.transpose()).rowwise()+C.row(k).segment(start,dim);
     for(size_t j=0;j<cl.num_vec_;j++)result.row(cl.ids()[j]).segment(start,dim)=a.row(j);
     start+=dim;
   }
 }
 return maxerr;
}
