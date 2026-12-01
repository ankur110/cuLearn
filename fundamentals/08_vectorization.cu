#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <iostream>
#include <vector>

constexpr int T=4096,D=4096,F=11008;

__global__ void residual_f4(const float* __restrict__ x,const float* __restrict__ r,
                            float* __restrict__ out) {
    size_t i=size_t(blockDim.x)*blockIdx.x+threadIdx.x;
    size_t n=size_t(T)*D/4;
    if(i<n){
        const float4* x4=reinterpret_cast<const float4*>(x);
        const float4* r4=reinterpret_cast<const float4*>(r);
        float4* out4=reinterpret_cast<float4*>(out);
        float4 a=x4[i];
        float4 b=r4[i];
        float4 c;
        c.x=a.x+b.x;
        c.y=a.y+b.y;
        c.z=a.z+b.z;
        c.w=a.w+b.w;
        out4[i]=c;
    }
}

__global__ void swiglu_v1(const __half* __restrict__ gu,__half* __restrict__ out) {
    size_t i=size_t(blockDim.x)*blockIdx.x+threadIdx.x;
    size_t t=blockIdx.y;
    if(i<F){
        size_t base=t*2*size_t(F);
        float g=__half2float(gu[base+i]);
        float u=__half2float(gu[base+F+i]);
        float sigmoid=1.0f/(1.0f+__expf(-g));
        float y=(g*sigmoid)*u;
        out[t*size_t(F)+i]=__float2half(y);
    }
}


__global__ void swiglu_v2(const __half* __restrict__ gu,__half* __restrict__ out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int t=blockIdx.y;
    if(i<F/2){
        const __half* g_row=gu+size_t(t)*2*F;
        const __half* u_row=g_row+F;
        __half* o_row=out+size_t(t)*F;

        float2 g=__half22float2(reinterpret_cast<const __half2*>(g_row)[i]);
        float2 u=__half22float2(reinterpret_cast<const __half2*>(u_row)[i]);

        float sx=g.x/(1.0f+__expf(-g.x));
        float sy=g.y/(1.0f+__expf(-g.y));

        reinterpret_cast<__half2*>(o_row)[i]=__floats2half2_rn(sx*u.x,sy*u.y);
    }
}


__global__ void swiglu_v3(const __half* __restrict__ gu,__half* __restrict__ out) {
    size_t i=size_t(blockDim.x)*blockIdx.x+threadIdx.x;
    size_t t=blockIdx.y;
    if(i<F/8){
        const __half* g_row=gu+t*2*F;
        const __half* u_row=g_row+F;
        __half* o_row=out+t*F;

        uint4 graw=reinterpret_cast<const uint4*>(g_row)[i];
        uint4 uraw=reinterpret_cast<const uint4*>(u_row)[i];

        const __half2* g2=reinterpret_cast<const __half2*>(&graw);
        const __half2* u2=reinterpret_cast<const __half2*>(&uraw);

        uint4 res;
        __half2* o2=reinterpret_cast<__half2*>(&res);

        #pragma unroll
        for(int k=0;k<4;k++){
            float2 g=__half22float2(g2[k]);
            float2 u=__half22float2(u2[k]);
            g.x=g.x/(1.0f+__expf(-g.x));
            g.y=g.y/(1.0f+__expf(-g.y));
            o2[k]=__floats2half2_rn(g.x*u.x,g.y*u.y);
        }

        reinterpret_cast<uint4*>(o_row)[i]=res;
    }
}

int main() {
    size_t nTD=size_t(T)*D,nGU=size_t(T)*2*F,nO=size_t(T)*F;
    std::vector<float> hx(nTD,1.0f),hr(nTD,2.0f);
    std::vector<__half> hgu(nGU);
    for(size_t k=0;k<nGU;++k)
        hgu[k]=__float2half((k%(2*F))<F?1.0f:2.0f);

    float *x,*r,*o32; __half *gu,*o16;
    cudaMalloc(&x,nTD*4); cudaMalloc(&r,nTD*4); cudaMalloc(&o32,nTD*4);
    cudaMalloc(&gu,nGU*2); cudaMalloc(&o16,nO*2);
    cudaMemcpy(x,hx.data(),nTD*4,cudaMemcpyHostToDevice);
    cudaMemcpy(r,hr.data(),nTD*4,cudaMemcpyHostToDevice);
    cudaMemcpy(gu,hgu.data(),nGU*2,cudaMemcpyHostToDevice);

    cudaEvent_t t0,t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float ms;
    __half first,last;

    {
        size_t n4=nTD/4;
        dim3 block(256);
        dim3 grid((n4+255)/256);
        residual_f4<<<grid,block>>>(x,r,o32);
        cudaEventRecord(t0);
        for(int k=0;k<20;++k) residual_f4<<<grid,block>>>(x,r,o32);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        cudaEventElapsedTime(&ms,t0,t1); ms/=20;
        double bytes=3.0*nTD*4;
        float h0; cudaMemcpy(&h0,o32,4,cudaMemcpyDeviceToHost);
        std::cout<<"residual_f4: "<<ms<<" ms, "<<bytes/(ms*1e6)<<" GB/s"
                 <<" | out[0] = "<<h0<<"\n";
    }

    {
        cudaMemset(o16,0,nO*2);
        dim3 block(256);
        dim3 grid(F/256,T);
        swiglu_v1<<<grid,block>>>(gu,o16);
        cudaEventRecord(t0);
        for(int k=0;k<20;++k) swiglu_v1<<<grid,block>>>(gu,o16);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        cudaEventElapsedTime(&ms,t0,t1); ms/=20;
        double bytes=(nGU+nO)*2.0;
        cudaMemcpy(&first,o16,2,cudaMemcpyDeviceToHost);
        cudaMemcpy(&last,o16+nO-1,2,cudaMemcpyDeviceToHost);
        std::cout<<"swiglu_v1:   "<<ms<<" ms, "<<bytes/(ms*1e6)<<" GB/s"
                 <<" | out[0] = "<<__half2float(first)
                 <<" | out[last] = "<<__half2float(last)<<"\n";
    }

    {
        cudaMemset(o16,0,nO*2);
        dim3 block(256);
        dim3 grid((F/2+255)/256,T);
        swiglu_v2<<<grid,block>>>(gu,o16);
        cudaEventRecord(t0);
        for(int k=0;k<20;++k) swiglu_v2<<<grid,block>>>(gu,o16);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        cudaEventElapsedTime(&ms,t0,t1); ms/=20;
        double bytes=(nGU+nO)*2.0;
        cudaMemcpy(&first,o16,2,cudaMemcpyDeviceToHost);
        cudaMemcpy(&last,o16+nO-1,2,cudaMemcpyDeviceToHost);
        std::cout<<"swiglu_v2:   "<<ms<<" ms, "<<bytes/(ms*1e6)<<" GB/s"
                 <<" | out[0] = "<<__half2float(first)
                 <<" | out[last] = "<<__half2float(last)<<"\n";
    }

    {
        cudaMemset(o16,0,nO*2);
        dim3 block(128);
        dim3 grid((F/8+127)/128,T);
        swiglu_v3<<<grid,block>>>(gu,o16);
        cudaEventRecord(t0);
        for(int k=0;k<20;++k) swiglu_v3<<<grid,block>>>(gu,o16);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        cudaEventElapsedTime(&ms,t0,t1); ms/=20;
        double bytes=(nGU+nO)*2.0;
        cudaMemcpy(&first,o16,2,cudaMemcpyDeviceToHost);
        cudaMemcpy(&last,o16+nO-1,2,cudaMemcpyDeviceToHost);
        std::cout<<"swiglu_v3:   "<<ms<<" ms, "<<bytes/(ms*1e6)<<" GB/s"
                 <<" | out[0] = "<<__half2float(first)
                 <<" | out[last] = "<<__half2float(last)<<"\n";
    }

    std::cout<<cudaGetErrorString(cudaGetLastError())<<"\n";
}
