"""Derive isolated experimental kernels; frozen sources are read-only."""
from .common import *
def replace_once(text,old,new):
 assert old in text,old[:100]
 return text.replace(old,new)
def main():
 old=ROOT/'baseline/stpq/decoupled_sc_v3';dest=HERE/'cuda';dest.mkdir(exist_ok=True)
 s=(old/'stage1_sc_v3.cu').read_text()
 s=s.replace('// P1-B: packed 10/8-bit HBM head, on-chip FP16 decode, unchanged 32-query WMMA.',
 '// P1 validation: 8/9/10-bit segments, dynamic 32-aligned boundaries, optional self exclusion.')
 s=replace_once(s,'int nc,int tc,float* os,int* oi){','int nc,int tc,float* os,int* oi,int d0,int b0,int b1,int stride0,int stride1,const int* exclude){')
 begin=s.index('    bool first=kd<128;');end=s.index('\n   }else{',begin)
 s=s[:begin]+'''    int col=kd+tile*16;
    if(col<d){
     bool first=col<d0;int bits=first?b0:b1;float scale=first?scale0[cb+row]:scale1[cb+row];
     int local=first?col:col-d0;
     const uint8_t* bytes=(first?code0:code1)+size_t(cb+row)*(first?stride0:stride1)+local*bits/8;
     // 9-bit /16D =18B: use aligned uint16 loads, never misaligned uint32.
     unsigned v[5];unsigned short z[9];
     if(bits==9){const unsigned short* p=reinterpret_cast<const unsigned short*>(bytes);
      #pragma unroll
      for(int t=0;t<9;++t)z[t]=p[t];
     }else{const unsigned* p=reinterpret_cast<const unsigned*>(bytes);v[0]=p[0];v[1]=p[1];v[2]=p[2];v[3]=p[3];v[4]=bits==10?p[4]:0;}
     #pragma unroll
     for(int j=0;j<16;++j){int bit=j*bits;unsigned u;
      if(bits==9){int w=bit/16,shift=bit%16;u=unsigned(z[w])>>shift;if(shift+bits>16)u|=unsigned(z[w+1])<<(16-shift);}
      else{int w=bit/32,shift=bit%32;u=v[w]>>shift;if(shift+bits>32)u|=v[w+1]<<(32-shift);}
      u&=(1u<<bits)-1;sv[dst+j]=__float2half_rn((float(u)-float((1<<bits)-1)*.5f)*scale);
     }
    }else{
     #pragma unroll
     for(int j=0;j<16;++j)sv[dst+j]=__float2half_rn(0.f);
    }'''+s[end:]
 s=replace_once(s,'    if(score>bs[LK-1]){','    if(exclude&&idx==exclude[qids[qb+owned]])continue;\n    if(score>bs[LK-1]){')
 s=replace_once(s,'int64_t tc,int64_t lk,bool use_beta){','int64_t tc,int64_t lk,bool use_beta,int64_t d0,int64_t b0,int64_t b1,torch::Tensor exclude){')
 s=replace_once(s,'q.size(1)==256','q.size(1)>0&&q.size(1)<=256&&q.size(1)%32==0')
 s=replace_once(s,'h.size(1)==160&&code1.device()','h.size(1)==d0*b0/8&&code1.device()')
 s=replace_once(s,'code1.size(1)==128','code1.size(1)==(q.size(1)-d0)*b1/8')
 s=replace_once(s,' int d=256,nc=offsets.numel()-1;',' int d=q.size(1),nc=offsets.numel()-1;\n TORCH_CHECK(d0>0&&d0<=d&&d0%32==0&&(b0==8||b0==9||b0==10)&&(b1==8||b1==9||b1==10),"head segment rules");\n TORCH_CHECK(exclude.is_cuda()&&exclude.scalar_type()==torch::kInt32&&exclude.is_contiguous()&&(exclude.numel()==0||exclude.numel()==q.size(0)),"exclude rows");')
 s=replace_once(s,'scores.data_ptr<float>(),ids.data_ptr<int>())','scores.data_ptr<float>(),ids.data_ptr<int>(),d0,b0,b1,h.size(1),code1.size(1),exclude.numel()?exclude.data_ptr<int>():nullptr)')
 (dest/'stage1_packed.cu').write_text(s)
 s=(old/'fused_sc_rerank_v3.cu').read_text()
 s=replace_once(s,'int tc,int lk,int r,int d,int dh,int dm,int df,int mode,','int tc,int lk,int r,int d,int dh,int dm,int df,int mode,int d0,int b0,int b1,int stride0,int stride1,')
 s=s.replace('basecol<256','basecol<df').replace('size_t(row)*224','size_t(row)*(df*7/8)').replace('q[qi*d+256+basecol+lane]','q[qi*d+dh+basecol+lane]').replace('col<256','col<dh')
 s=replace_once(s,'bool first=col<128;int j=first?col:col-128,bits=first?10:8,bit=j*bits,wi=bit/32,shift=bit%32;',
 'bool first=col<d0;int j=first?col:col-d0,bits=first?b0:b1,bit=j*bits,wi=bit/32,shift=bit%32;')
 s=s.replace('(first?160:128)','(first?stride0:stride1)').replace('u&=first?1023u:255u;','u&=(1u<<bits)-1;').replace('(first?511.5f:127.5f)','(float((1<<bits)-1)*.5f)')
 s=replace_once(s,'int64_t lk,int64_t r,int64_t mode,bool debug){','int64_t lk,int64_t r,int64_t mode,bool debug,int64_t d0,int64_t b0,int64_t b1){')
 s=replace_once(s,' int dh=256,dm=0,df=256,d=q.size(1),tc=ls.size(1)/lk;auto n=h.size(0);',
 ' int df=far.size(1)*8/7,d=q.size(1),dh=d-df,dm=0,tc=ls.size(1)/lk;auto n=h.size(0);')
 s=replace_once(s,'d==512&&h.size(1)==160&&mid.size(1)==128&&far.size(1)==224',
 'dh>0&&dh<=256&&dh%32==0&&d0>0&&d0<=dh&&d0%32==0&&df>0&&df%32==0&&h.size(1)==d0*b0/8&&mid.size(1)==(dh-d0)*b1/8&&far.size(1)==df*7/8')
 s=replace_once(s,'tc,lk,r,d,dh,dm,df,mode,ids.data_ptr<int>()','tc,lk,r,d,dh,dm,df,mode,d0,b0,b1,h.size(1),mid.size(1),ids.data_ptr<int>()')
 (dest/'fused_packed.cu').write_text(s)
 (dest/'packed_bindings.cpp').write_text('''#include <torch/extension.h>
using T=torch::Tensor;
std::vector<T> stage1(T,T,T,T,T,T,T,T,T,T,T,int64_t,int64_t,bool,int64_t,int64_t,int64_t,T);
T merge_keys(T,T,T);
std::vector<T> fused_merge_rerank(T,T,T,T,T,T,T,T,T,T,T,T,int64_t,int64_t,int64_t,bool,int64_t,int64_t,int64_t);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("stage1",&stage1);m.def("merge_keys",&merge_keys);m.def("fused",&fused_merge_rerank);}
''')
 # Mode A calibration only: identical scan plus explicit self-row exclusion.
 olda=ROOT/'baseline/stpq/tri_tier_v3';s=(olda/'stage1_beta_v3.cu').read_text()
 s=replace_once(s,'int nc,int tc,float* os,int* oi){','int nc,int tc,float* os,int* oi,const int* exclude){')
 s=replace_once(s,'    if(score>bs[LK-1]){','    if(exclude&&idx==exclude[qids[qb+owned]])continue;\n    if(score>bs[LK-1]){')
 s=replace_once(s,'int64_t tc,int64_t lk,bool use_beta){','int64_t tc,int64_t lk,bool use_beta,torch::Tensor exclude){')
 s=replace_once(s,'scores.data_ptr<float>(),ids.data_ptr<int>())','scores.data_ptr<float>(),ids.data_ptr<int>(),exclude.numel()?exclude.data_ptr<int>():nullptr)')
 (dest/'stage1_fp16_exclude.cu').write_text(s)
 (dest/'fused_fp16.cu').write_text((olda/'fused_tri_tier_rerank_v3.cu').read_text())
 (dest/'fp16_bindings.cpp').write_text('''#include <torch/extension.h>
using T=torch::Tensor;
std::vector<T> stage1(T,T,T,T,T,T,T,T,int64_t,int64_t,bool,T);
std::vector<T> fused_merge_rerank(T,T,T,T,T,T,T,T,T,T,T,int64_t,int64_t,int64_t,bool);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("stage1",&stage1);m.def("fused",&fused_merge_rerank);}
''')
 print('Derived isolated kernels')
if __name__=='__main__':main()
