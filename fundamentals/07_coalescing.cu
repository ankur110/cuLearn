%%writefile t1.cu
#include <cuda_runtime.h>
#include <iostream>
#include <vector>

constexpr int T = 4096, D = 4096, V = 32000;


__global__ void residual_1d(const float* __restrict__ x, const float* __restrict__ r,
                            float* __restrict__ out) {
    size_t(i)=size_t(blockDim.x)*blockIdx.x+threadIdx.x;
    if(i<size_t(T)*D){
        out[i]=x[i]+r[i];
    }
}


__global__ void residual_2d(const float* __restrict__ x, const float* __restrict__ r,
                            float* __restrict__ out) {
    int d=blockDim.x*blockIdx.x+threadIdx.x;
    int t=blockDim.y*blockIdx.y+threadIdx.y;
    if(t<T && d<D){
        size_t i=size_t(t)*D+d;
        out[i]=x[i]+r[i];
    }
}


__global__ void residual_2d_bad(const float* __restrict__ x, const float* __restrict__ r,
                                float* __restrict__ out) {
    int t=blockDim.x*blockIdx.x+threadIdx.x;
    int d=blockDim.y*blockIdx.y+threadIdx.y;
    if(t<T && d<D){
        size_t i=size_t(t)*D+d;
        out[i]=x[i]+r[i];
    }
    
}


__global__ void embedding(const int* __restrict__ ids, const float* __restrict__ table,
                          float* __restrict__ out) {
    int t=blockIdx.x;
    if(t<T){
        int tok_id=ids[t];
        size_t tbase=size_t(tok_id)*D;
        size_t obase=size_t(t)*D;
        for(int d=threadIdx.x;d<D;d+=blockDim.x){
            out[obase+d]=table[tbase+d];
        }
    }
}


__global__ void embedding_bad(const int* __restrict__ ids, const float* __restrict__ table,
                              float* __restrict__ out) {
    int t=blockDim.x*blockIdx.x+threadIdx.x;
    if(t<T){
        int tok_id=ids[t];
        size_t tbase=size_t(tok_id)*D;
        size_t obase=size_t(t)*D;
        for(int d=0;d<D;++d){
            out[obase+d]=table[tbase+d];
        }
    }
}

int main() {
    size_t nTD = size_t(T) * D, nVD = size_t(V) * D;
    std::vector<float> hx(nTD, 1.0f), hr(nTD, 2.0f), htab(nVD, 0.5f), hout(nTD);
    std::vector<int> hids(T);
    for (int t = 0; t < T; ++t) hids[t] = (t * 7919) % V;      

    float *x, *r, *tab, *out; int* ids;
    cudaMalloc(&x, nTD * 4); cudaMalloc(&r, nTD * 4); cudaMalloc(&out, nTD * 4);
    cudaMalloc(&tab, nVD * 4); cudaMalloc(&ids, T * 4);
    cudaMemcpy(x, hx.data(), nTD * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(r, hr.data(), nTD * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(tab, htab.data(), nVD * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ids, hids.data(), T * 4, cudaMemcpyHostToDevice);

    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float ms;

    {
        dim3 block(256);
        dim3 grid((nTD + 255) / 256);                 
        residual_1d<<<grid, block>>>(x, r, out);      
        cudaEventRecord(t0);
        for (int k = 0; k < 20; ++k) residual_1d<<<grid, block>>>(x, r, out);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        cudaEventElapsedTime(&ms, t0, t1); ms /= 20;
        double bytes = 3.0 * nTD * 4;                 
        std::cout << "residual_1d:     " << ms << " ms, " << bytes / (ms * 1e6) << " GB/s\n";
    }


    {
        dim3 block(32, 8);
        dim3 grid(D / 32, T / 8);                     
        residual_2d<<<grid, block>>>(x, r, out);
        cudaEventRecord(t0);
        for (int k = 0; k < 20; ++k) residual_2d<<<grid, block>>>(x, r, out);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        cudaEventElapsedTime(&ms, t0, t1); ms /= 20;
        double bytes = 3.0 * nTD * 4;
        std::cout << "residual_2d:     " << ms << " ms, " << bytes / (ms * 1e6) << " GB/s\n";
    }


    {
        dim3 block(32, 8);
        dim3 grid(T / 32, D / 8);                     
        residual_2d_bad<<<grid, block>>>(x, r, out);
        cudaEventRecord(t0);
        for (int k = 0; k < 20; ++k) residual_2d_bad<<<grid, block>>>(x, r, out);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        cudaEventElapsedTime(&ms, t0, t1); ms /= 20;
        double bytes = 3.0 * nTD * 4;
        std::cout << "residual_2d_bad: " << ms << " ms, " << bytes / (ms * 1e6) << " GB/s\n";
    }


    {
        dim3 block(256);
        dim3 grid(T);                                 
        embedding<<<grid, block>>>(ids, tab, out);
        cudaEventRecord(t0);
        for (int k = 0; k < 20; ++k) embedding<<<grid, block>>>(ids, tab, out);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        cudaEventElapsedTime(&ms, t0, t1); ms /= 20;
        double bytes = 2.0 * nTD * 4 + T * 4.0;       
        std::cout << "embedding:       " << ms << " ms, " << bytes / (ms * 1e6) << " GB/s\n";
    }


    {
        dim3 block(256);
        dim3 grid((T + 255) / 256);                   
        embedding_bad<<<grid, block>>>(ids, tab, out);
        cudaEventRecord(t0);
        for (int k = 0; k < 20; ++k) embedding_bad<<<grid, block>>>(ids, tab, out);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        cudaEventElapsedTime(&ms, t0, t1); ms /= 20;
        double bytes = 2.0 * nTD * 4 + T * 4.0;
        std::cout << "embedding_bad:   " << ms << " ms, " << bytes / (ms * 1e6) << " GB/s\n";
    }

    cudaMemcpy(hout.data(), out, nTD * 4, cudaMemcpyDeviceToHost);
    std::cout << cudaGetErrorString(cudaGetLastError()) << " | out[0] = " << hout[0] << "\n";
}
    