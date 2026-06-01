# CUDA Prefix Maximum Vector Operations

## Overview

This project implements Prefix Maximum computation using CUDA Python (Numba) on a large vector dataset containing 10 million floating-point values.

The project demonstrates GPU parallel programming concepts including:

- CUDA Kernel Programming
- Thread Indexing
- GPU Memory Allocation
- Host-to-Device Data Transfer
- Device-to-Host Data Transfer
- Parallel Vector Processing

---

## Practical Information

**Course:** Concurrent Programming Practical

**Question Code:** 25201328

**Difficulty Level:** Easy (CO2)

**Dataset:** DS1 – Vector Operations Dataset

**Implementation:** CUDA Python (Numba)

---

## Aim

To implement Prefix Maximum computation on a large vector using CUDA parallel programming and compare GPU-based execution with sequential processing.

---

## Dataset

### DS1 – Vector Operations Dataset

- Size: 10 Million Floating-Point Values
- Data Type: Float32
- Application: Large-Scale Vector Processing

---

## Theory

Prefix Maximum is an operation in which every output element stores the maximum value encountered from the beginning of the vector up to the current index.

### Example

Input:

```text
[3, 1, 5, 2, 8]
```

Output:

```text
[3, 3, 5, 5, 8]
```

Mathematically:

```text
Output[i] = max(Input[0], Input[1], ..., Input[i])
```

CUDA allows multiple threads to process vector elements simultaneously, improving performance for large datasets.

---

## Algorithm

1. Generate a large input vector.
2. Allocate memory on the GPU.
3. Copy input vector from CPU to GPU.
4. Configure CUDA blocks and threads.
5. Launch Prefix Maximum CUDA kernel.
6. Each thread computes the maximum value from index 0 to its position.
7. Store results in the output vector.
8. Copy results back to CPU.
9. Display output.
10. Verify correctness.

---

## Result

The Prefix Maximum operation was successfully implemented using CUDA Python (Numba). The GPU computed cumulative maximum values efficiently for large-scale vector datasets.

---

## Technologies Used

- Python
- CUDA
- Numba
- NumPy
- NVIDIA GPU
- Google Colab

---

## Learning Outcomes

- Understanding CUDA kernels
- GPU memory management
- Thread indexing
- Parallel vector processing
- Host-device communication

---

## Author

Jay Prakash
M.Tech Artificial Intelligence
Dr. B.R. Ambedkar National Institute of Technology Jalandhar
