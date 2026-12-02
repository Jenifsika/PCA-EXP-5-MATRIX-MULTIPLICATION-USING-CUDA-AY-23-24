# PCA-EXP-5-MATRIX-MULTIPLICATION-USING-CUDA-AY-23-24
<h3>AIM:</h3>
<h3>ENTER YOUR NAME</h3> Annie Jenifsika A
<h3>ENTER YOUR REGISTER NO</h3> 212224230019
<h3>EX. NO</h3> 5
<h3>DATE</h3> 02/12/2026
<h1> <align=center> MATRIX MULTIPLICATION USING CUDA </h3>
  Implement Matrix Multiplication using GPU.</h3>

## AIM:
To perform Matrix Multiplication using CUDA and check its performance with nvprof.
## EQUIPMENTS REQUIRED:
Hardware – PCs with NVIDIA GPU & CUDA NVCC
Google Colab with NVCC Compiler
## PROCEDURE:
1.	Define Constants: Define the size of the matrices (SIZE) and the size of the CUDA blocks (BLOCK_SIZE).
2.	Kernel Function: Define a CUDA kernel function matrixMultiply that performs the matrix multiplication.
3.	In the main function, perform the following steps:
4.	Initialize Matrices: Initialize the input matrices ‘a’ and ‘b’ with some values.
5.	Allocate Device Memory: Allocate memory on the GPU for the input matrices ‘a’ and ‘b’, and the output matrix ‘c’.
6.	Copy Matrices to Device: Copy the input matrices from host (CPU) memory to device (GPU) memory.
7.	Set Grid and Block Sizes: Set the grid and block sizes for the CUDA kernel launch.
8.	Start Timer: Start a timer to measure the execution time of the kernel.
9.	Launch Kernel: Launch the matrixMultiply kernel with the appropriate grid and block sizes, and the input and output matrices as arguments.
10.	Copy Result to Host: After the kernel execution, copy the result matrix from device memory to host memory.
11.	Stop Timer: Stop the timer and calculate the elapsed time.
12.	Print Result: Print the result matrix and the elapsed time.
13.	Free Device Memory: Finally, free the device memory that was allocated for the matrices.
## PROGRAM:
```
%%writefile matrix_add_unified_memset_compare.cu

#include <stdio.h>
#include <cuda_runtime.h>
#include <sys/time.h>

#define CHECK(call) \
{ \
    const cudaError_t error = call; \
    if (error != cudaSuccess) \
    { \
        printf("Error: %s:%d, code:%d, reason:%s\n", \
            __FILE__, __LINE__, error, cudaGetErrorString(error)); \
        exit(1); \
    } \
}

inline double seconds()
{
    struct timeval tp;
    gettimeofday(&tp, NULL);
    return (double)tp.tv_sec + (double)tp.tv_usec * 1e-6;
}

void initialData(float *ip, int size)
{
    for (int i = 0; i < size; i++)
        ip[i] = (float)(rand() & 0xFF) / 10.0f;
}

__global__ void sumMatrixGPU(float *A, float *B, float *C, int nx, int ny)
{
    unsigned int ix = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int iy = threadIdx.y + blockIdx.y * blockDim.y;

    if (ix < nx && iy < ny)
    {
        int idx = iy * nx + ix;
        C[idx] = A[idx] + B[idx];
    }
}

int main()
{
    printf("Unified Memory Matrix Addition: memset vs no memset\n");

    int nx = 1 << 12;
    int ny = 1 << 12;
    int n = nx * ny;
    size_t nBytes = n * sizeof(float);

    float *A, *B, *C1, *C2;
    CHECK(cudaMallocManaged(&A, nBytes));
    CHECK(cudaMallocManaged(&B, nBytes));
    CHECK(cudaMallocManaged(&C1, nBytes)); // WITH memset
    CHECK(cudaMallocManaged(&C2, nBytes)); // WITHOUT memset

    initialData(A, n);
    initialData(B, n);

    dim3 block(32, 32);
    dim3 grid((nx + 31) / 32, (ny + 31) / 32);

    // ---------------- WITH MEMSET ----------------
    CHECK(cudaMemset(C1, 0, nBytes));

    double start = seconds();
    sumMatrixGPU<<<grid, block>>>(A, B, C1, nx, ny);
    CHECK(cudaDeviceSynchronize());
    double time_with = seconds() - start;

    printf("GPU Time WITH memset: %f sec\n", time_with);

    // ---------------- WITHOUT MEMSET ----------------
    // NOTE: C2 is NOT memset → reused memory

    start = seconds();
    sumMatrixGPU<<<grid, block>>>(A, B, C2, nx, ny);
    CHECK(cudaDeviceSynchronize());
    double time_without = seconds() - start;

    printf("GPU Time WITHOUT memset: %f sec\n", time_without);

    // Cleanup
    CHECK(cudaFree(A));
    CHECK(cudaFree(B));
    CHECK(cudaFree(C1));
    CHECK(cudaFree(C2));

    CHECK(cudaDeviceReset());
    return 0;
}
```
```
!nvcc -arch=sm_75 matmul.cu -o matmul
!nsys profile --stats=true ./matmul
```

## OUTPUT:
<img width="1920" height="1200" alt="image" src="https://github.com/user-attachments/assets/719fb51e-5933-4419-b80b-4b863665acae" />
<img width="1920" height="1200" alt="image" src="https://github.com/user-attachments/assets/f7f498c8-e904-4b59-856a-e31d26d08be6" />


## RESULT:
Thus the program has been executed by using CUDA to mulptiply two matrices. It is observed that there are variations in host and device elapsed time. Device took ________618,945 ______time and host took ___0.000619________time.
