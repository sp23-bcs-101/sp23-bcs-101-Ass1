import numpy as np
import pycuda.autoinit
import pycuda.gpuarray as gpuarray
from pycuda.compiler import SourceModule
# CUDA kernel
kernel_code = """
global void hello(int *out)
{
int tid = blockIdx.x * blockDim.x + threadIdx.x;
Name: Muhammad Usman Ali Reg no: SP23BCS101
Program name: BS in computer science Semester: 6th
Course Instructor: Sir Akhzar Nazir Credit hours: 3
Course Title: P&DC Course code: CSC334
Batch: SP23 Section: SP23-BCS-C
2
out[tid] = tid; // write thread ID
}
"""
# Compile
mod = SourceModule(kernel_code)
hello = mod.get_function("hello")
# Prepare GPU array (8 threads total)
n_threads = 8
out_gpu = gpuarray.zeros(n_threads, dtype=np.int32)
# Launch <<<2,4>>>
hello(out_gpu, block=(4,1,1), grid=(2,1))
# Copy back and print
print("=== Hello from GPU threads ===")
for tid in out_gpu.get(): # .get() copies back to host
    print(f"Hello from thread {tid}")