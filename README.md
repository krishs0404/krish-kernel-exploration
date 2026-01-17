# CUDA GEMM Kernel Learning Journey

This repository documents my journey learning how to write high-performance GEMM (General Matrix Multiplication) kernels using CUDA. As I progress, I'll implement increasingly optimized versions, starting from the most basic naive implementation and working towards more sophisticated optimizations.

## What is GEMM?

GEMM (General Matrix Multiplication) is one of the most fundamental operations in linear algebra and forms the computational core of many machine learning and scientific computing workloads. It computes:

**C = α·A·B + β·C**

where:
- **A** is an M × K matrix
- **B** is a K × N matrix  
- **C** is an M × N matrix (input/output)
- **α** and **β** are scalar multipliers

GEMM is the foundation of many linear algebra libraries (BLAS), deep learning frameworks (CUDA, cuBLAS), and is critical for achieving peak GPU performance.

## Learning Path

### ✅ Phase 1: Naive Implementation (Current)

**File:** `naiveGEMM.cu`

This is the most basic implementation - a starting point to understand the fundamentals:

- **Strategy:** Each thread computes one element of the result matrix C
- **Thread mapping:** Thread at `(blockIdx.y, blockIdx.x)` computes `C[row, col]`
- **Computation:** Each thread performs a dot product between row `row` of A and column `col` of B
- **Memory access:** Each thread directly accesses global memory

**Key Learning Points:**
- Basic CUDA kernel structure (`__global__` functions)
- Thread indexing (blockIdx, blockDim, threadIdx)
- Bounds checking for variable-sized matrices
- Understanding memory layout (row-major vs column-major access patterns)

**Limitations:**
- No shared memory usage - poor memory bandwidth utilization
- No memory coalescing optimization - threads access memory inefficiently
- No loop unrolling or other optimizations
- Not suitable for production use

### 🎯 Future Phases (Coming Soon)

- **Phase 2:** Shared Memory Tiling - Use shared memory to cache tile data
- **Phase 3:** Memory Coalescing - Optimize memory access patterns
- **Phase 4:** Warp-level Optimizations - Leverage warp shuffles and reductions
- **Phase 5:** Tensor Core Usage - Utilize specialized hardware for mixed-precision
- **Phase 6:** Performance Profiling - Benchmark and optimize further

## Current Implementation: Naive GEMM

### Kernel Signature

```cuda
__global__ void gemm_naive(
    const float* A,  // M x K matrix
    const float* B,  // K x N matrix
    float* C,        // M x N output matrix
    int M, int N, int K
)
```

### How It Works

1. **Thread Identification:** Each thread calculates which matrix element it's responsible for:
   ```cuda
   int row = blockIdx.y * blockDim.y + threadIdx.y;
   int col = blockIdx.x * blockDim.x + threadIdx.x;
   ```

2. **Bounds Checking:** Ensures we don't access out-of-bounds elements:
   ```cuda
   if (row < M && col < N)
   ```

3. **Dot Product Computation:** Each thread computes the dot product:
   ```cuda
   float sum = 0.0f;
   for (int k = 0; k < K; k++) {
       sum += A[row * K + k] * B[k * N + col];
   }
   C[row * N + col] = sum;
   ```

### Usage Example

```cuda
// Define grid and block dimensions
dim3 blockSize(16, 16);  // 256 threads per block
dim3 gridSize((N + blockSize.x - 1) / blockSize.x,
              (M + blockSize.y - 1) / blockSize.y);

// Launch kernel
gemm_naive<<<gridSize, blockSize>>>(A, B, C, M, N, K);
cudaDeviceSynchronize();
```

## Repository Structure

```
CUDA/
├── naiveGEMM.cu     # Phase 1: Basic naive implementation
├── README.md        # This file - documentation of the journey
└── ...             # Future implementations will be added here
```

## Learning Resources

This journey is inspired by and learning from:
- NVIDIA CUDA Programming Guide
- Optimizing CUDA kernels for matrix multiplication
- Understanding GPU memory hierarchies
- Performance profiling with Nsight Compute/Systems

## Goals

Through this repository, I aim to:
1. ✅ Understand the basics of CUDA kernel programming
2. 🎯 Learn GPU memory hierarchies (global, shared, register)
3. 🎯 Master optimization techniques for compute-bound kernels
4. 🎯 Achieve performance comparable to optimized libraries
5. 🎯 Document the learning process for future reference

---

**Status:** In Progress | **Last Updated:** Learning Phase 1 - Naive Implementation
