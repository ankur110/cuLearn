#include <cuda_runtime.h>
#include <iostream>
#include <vector>

constexpr int M = 8192, N = 8192;
// __constant__ float c_x[N];               // ← used in Exercise B

// ===== TODO 1: kernel =====
__global__ void gemv(const float* __restrict__ A, const float* __restrict__ x,float* __restrict__ y) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=M) return;
    float sum=0.0;
    for(int j=0;j<N;j++){
        sum+=A[i*N+j]*x[j];
    }
    y[i]=sum;

}

int main() {
    std::vector<float> hA(size_t(M) * N, 1.0f), hx(N, 1.0f), hy(M);
    float *A, *x, *y;
    cudaMalloc(&A, hA.size() * sizeof(float));
    cudaMalloc(&x, N * sizeof(float));
    cudaMalloc(&y, M * sizeof(float));
    cudaMemcpy(A, hA.data(), hA.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(x, hx.data(), N * sizeof(float), cudaMemcpyHostToDevice);

    // ===== TODO 2: launch config =====
    int threads=128;
    dim3 block(threads), grid((M+threads-1)/threads);

    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    gemv<<<grid, block>>>(A, x, y);                       // warm-up
    cudaEventRecord(t0);
    for (int r = 0; r < 20; ++r) gemv<<<grid, block>>>(A, x, y);
    cudaEventRecord(t1); cudaEventSynchronize(t1);
    float ms; cudaEventElapsedTime(&ms, t0, t1); ms /= 20;

    // ===== TODO 3: bytes this kernel MUST move (your model) =====
    double bytes =double(M) * N * sizeof(float) +double(N) * sizeof(float) +double(M) * sizeof(float);

    cudaMemcpy(hy.data(), y, M * sizeof(float), cudaMemcpyDeviceToHost);
    std::cout << cudaGetErrorString(cudaGetLastError()) << " | y[0]=" << hy[0]
              << " | " << ms << " ms | " << bytes / (ms * 1e6) << " GB/s\n";
}