# CUDA Matrix Multiplication (SGEMM) Optimization Report

## 1. Problem & Objective
* **Problem:** Compute the matrix multiplication $C = A \times B$ for single-precision floating-point (`FP32`) matrices of size $N \times N$ ($2048 \times 2048$).
* **Target:** Optimize a custom CUDA kernel to achieve performance comparable to NVIDIA's standard **cuBLAS** library.
* **Hardware Environment:** NVIDIA GeForce RTX 2080 Ti (Compute Capability 7.5, 68 SMs).
* **Evaluation Metrics:**
  * Kernel execution time (`ms`)
  * Compute throughput (`GFLOPS`)
  * Relative performance compared to cuBLAS (`%`)

---

## 2. Development Milestones

### Milestone 1: Baseline (Basic Shared Memory Tiling) — *23/Nov/2026*
* **Approach:** Partitioned matrices $A$ and $B$ into sub-matrices (tiles) and loaded them iteratively into on-chip Shared Memory to reduce global memory bandwidth bottlenecks. Applied `__syncthreads()` after each phase to prevent race conditions.
* **Verification:** Output verified against cuBLAS with zero functional discrepancy.
* **Result:** Achieved **7,055.35 GFLOPS** (`2.43501 ms`), reaching **65.68%** of cuBLAS performance.

### Milestone 2: Tile Size & Resource Tuning — *23/Nov/2026*
* **Approach:** Tuned tile dimensions and thread block configurations (`16x16` block layout, 2D register tiling) to better utilize on-chip Shared Memory (`16.38 KB/block`) and register files (`124 registers/thread`).
* **Result:** Increased throughput to **7,545.39 GFLOPS** (`2.27687 ms`), reaching **70.74%** of cuBLAS performance (+5.06% improvement over Baseline).

### Milestone 3: Vectorized Shared Loads, Conflict Elimination & Software Prefetching — *29/Nov/2026*
* **Approach:**
  * **Matrix $A$ Transposition & 128-bit Vectorized Shared Loads (`float4`):** Transposed $A$ upon writing to Shared Memory (`ds_A`) so threads access contiguous elements along the inner loop, allowing the compiler to coalesce 32-bit reads into 128-bit `LDS.128` instructions.
  * **Shared Load Bank Conflict Elimination:** Resolved 2-way bank conflicts in Shared Memory loads caused by strided `float4` accesses by splitting each thread's 8-element workload into two `float4` chunks spaced 64 elements apart (`row_start = ty * 4`, `col_start = tx * 4`, plus `+ 64` offset) alongside `+ 4` array padding. This eliminated >99.8% of Shared Load bank conflicts (dropping from `33.57M` to `39.5K`).
  * **Register-Level Software Prefetching:** Pre-loaded Phase 0 outside the main loop and issued non-blocking Global Memory loads for phase `ph + 1` into temporary registers (`prefetch_a`, `prefetch_b`) prior to computing phase `ph`, overlapping memory latency with FMA execution.
  * **Loop Unrolling:** Applied `#pragma unroll` to inner computation and data-loading loops to maximize instruction-level parallelism (ILP) and keep accumulator arrays (`sum[8][8]`) strictly in hardware registers without local memory spilling.
* **Verification:** Output verified against cuBLAS with zero functional discrepancy.
* **Result:** Increased throughput to **8,737.48 GFLOPS** (`1.96623 ms`), reaching **82.31%** of cuBLAS performance (+11.57% jump over Milestone 2).

---

## 3. Performance Benchmark ($N = 2048$)

| Implementation | Execution Time (ms) | Throughput (GFLOPS) | % of cuBLAS | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Milestone 1: Baseline (Shared Mem)** | 2.43501 | 7,055.35 | 65.68% | Passed |
| **Milestone 2: Tuned Tile Size** | 2.27687 | 7,545.39 | 70.74% | Passed |
| **Milestone 3: Vectorized LDS + Prefetch** | **1.96623** | **8,737.48** | **82.31%** | **Current** |
| **NVIDIA cuBLAS (Reference)** | 1.61832 | 10,615.90 | 100.00% | Reference |

---

## 4. Bottleneck Analysis (via NVIDIA Nsight Compute)

Profiling the Milestone 3 `matrixMulKernel` (`1.97 ms` duration) confirms that floating-point instruction counts (`FFMA`, ~268M instructions) now match **cuBLAS** 1:1 with zero register spilling. The remaining **17.69% performance gap** is driven by two primary factors:

1. **Excess Scalar Global Load/Store & Address Arithmetic Instructions**
   * **Observation:** Nsight Compute's *Executed Instruction Categories* shows that our kernel executes roughly **3x more Load/Store instructions** (~80M vs. ~25M) and **3x more Integer instructions** (~33M vs. ~10M) than cuBLAS.
   * **Root Cause:** Global memory reads (`A`, `B`) and output writes (`C`) are still performed using scalar 32-bit `float` operations (`LDG.E` / `STG.E`) inside loops, generating significant address-calculation overhead (`IMAD`/`IADD3`).
2. **Residual Shared Store Bank Conflicts**
   * **Observation:** While Shared Load conflicts are resolved (`28.39%` peak utilization, ~0 conflicts), Shared Store operations (`STS`) still exhibit a **2.1-way bank conflict** (`4,547,494` conflicts) when writing transposed columns of $A$ (`ds_A[tx][ty + b * 16]`) due to the 132-element row stride ($132 \bmod 32 = 4$ banks). Although Shared Store utilizes only `4.92%` of peak bandwidth, eliminating this removes unnecessary `MIO` queue pressure.

---

## 5. Next Steps

- [x] **Eliminate Shared Load Bank Conflicts:** Restructured thread-to-data mapping into `float4` pairs spaced by 64 elements with `+4` padding.
- [x] **Implement Software Prefetching & Unrolling:** Overlapped global memory fetches with FMA compute and unrolled inner loops.
- [ ] **Vectorize Global Memory Access (`float4` LDG/STG):** Replace scalar global loads (`A`, `B`) and global stores (`C`) with 128-bit `float4` transactions to reduce `Load/Store` and `Integer` instruction counts by up to 75%.
- [ ] **Eliminate Shared Store Bank Conflicts (XOR Swizzling):** Apply column index XOR swizzling (`col ^ (tx * 4)`) when writing/reading `ds_A` to bring Shared Store bank conflicts down to zero.
- [ ] **Shared Memory Double Buffering:** Allocate double-buffered shared memory tiles (`ds_A[2][...]`, `ds_B[2][...]`) to eliminate one `__syncthreads()` barrier per K-loop iteration.
