// Independent implementation of the documented noise-shaped coordinate policy.
// One block per vector; 256 threads evaluate 256 candidate codewords in parallel.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__device__ void stat(const float* r, const float* x, const half* books,
                    int m, int code, double inv, double &n, double &p) {
    n=0; p=0;
    for(int j=0;j<2;++j) {
        double e=double(r[2*m+j])-double(__half2float(books[(m*256+code)*2+j]));
        n+=e*e; p+=e*double(x[2*m+j])*inv;
    }
}

__device__ int argmin(double v, double* vals, int* ids) {
    int t=threadIdx.x; vals[t]=v; ids[t]=t; __syncthreads();
    for(int s=128;s;s/=2) {
        if(t<s && (vals[t+s]<vals[t] || (vals[t+s]==vals[t] && ids[t+s]<ids[t]))) {
            vals[t]=vals[t+s]; ids[t]=ids[t+s];
        }
        __syncthreads();
    }
    return ids[0];
}

__global__ void encode_rows(const float* x, const float* r, const half* books,
                           uint8_t* out, int d, double threshold, int rounds, bool avq) {
    int row=blockIdx.x, t=threadIdx.x, mcount=d/2;
    x+=row*d; r+=row*d; out+=row*mcount;
    __shared__ double vals[256], old_n[256], old_p[256], inv, eta, total;
    __shared__ int ids[256], order[256], changed;
    if(t==0) {
        double norm=0; for(int j=0;j<d;++j) norm+=double(x[j])*double(x[j]);
        inv=1.0/sqrt(norm); eta=(d-1)*threshold*threshold/(norm-threshold*threshold); total=0;
    }
    __syncthreads();
    for(int m=0;m<mcount;++m) {
        double n,p; stat(r,x,books,m,t,inv,n,p);
        int best=argmin(n,vals,ids);
        if(t==0) {
            out[m]=best; order[m]=m;
            stat(r,x,books,m,best,inv,old_n[m],old_p[m]); total+=old_p[m];
        }
        __syncthreads();
    }
    if(!avq) return;
    if(t==0) {
        // Fixed descending initial error; stable subspace-ID ties.
        for(int i=1;i<mcount;++i) {
            int key=order[i],j=i-1;
            while(j>=0 && old_n[order[j]]<old_n[key]) {order[j+1]=order[j];--j;}
            order[j+1]=key;
        }
    }
    __syncthreads();
    for(int sweep=0;sweep<rounds;++sweep) {
        if(t==0) changed=0;
        __syncthreads();
        for(int j=0;j<mcount;++j) {
            int m=order[j]; double n,p; stat(r,x,books,m,t,inv,n,p);
            double np=total-old_p[m]+p;
            double pd=np*np-total*total;
            double delta=n-old_n[m]+(eta-1)*pd;
            if(pd>0) delta=INFINITY;
            if(t==out[m]) delta=0;
            int best=argmin(delta,vals,ids);
            if(t==0 && vals[0]<0) {
                double bn,bp; stat(r,x,books,m,best,inv,bn,bp);
                total=total-old_p[m]+bp; old_n[m]=bn;old_p[m]=bp;
                out[m]=best;changed=1;
            }
            __syncthreads();
        }
        if(!changed) break;
    }
}

torch::Tensor encode(torch::Tensor x, torch::Tensor r, torch::Tensor books,
                     double threshold, int64_t rounds, bool avq) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type()==torch::kFloat32 && x.is_contiguous(), "x CUDA FP32 contiguous");
    TORCH_CHECK(r.device()==x.device() && r.scalar_type()==x.scalar_type() && r.sizes()==x.sizes() && r.is_contiguous(), "residual mismatch");
    TORCH_CHECK(x.dim()==2 && x.size(1)==128, "initial encoder supports SIFT128");
    TORCH_CHECK(books.device()==x.device() && books.scalar_type()==torch::kFloat16 && books.is_contiguous() && books.dim()==3 && books.size(0)==64 && books.size(1)==256 && books.size(2)==2, "book shape/type");
    TORCH_CHECK(threshold>0 && threshold<1 && rounds>=0 && rounds<=10, "invalid parameters");
    c10::cuda::CUDAGuard guard(x.device());
    auto y=torch::empty({x.size(0),64},x.options().dtype(torch::kUInt8));
    if(x.size(0)) {
        encode_rows<<<x.size(0),256,0,c10::cuda::getCurrentCUDAStream(x.get_device())>>>(
            x.data_ptr<float>(),r.data_ptr<float>(),reinterpret_cast<half*>(books.data_ptr()),
            y.data_ptr<uint8_t>(),128,threshold,rounds,avq);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return y;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("encode",&encode);}
