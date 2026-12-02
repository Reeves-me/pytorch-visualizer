# Summary of our findings here:

We tested how well PyTorch solves Ax = b on Macs. We wanted to know two things: how much accuracy you lose when you use less precise numbers, and whether the Mac's GPU is actually faster than its CPU. We specifically focused on Apple Macs using the M3 Pro and M2 Max; the script also runs on Linux and Windows, CPU only, and does not check the GPU for Linux and Windows. All the results and conclusions that are made are about Macs.

**The result:**
The Mac GPU only beats the CPU on big matrices, past about n ≈ 1100 on the M3 Pro and n ≈ 2300 on the M2 Max. It's just as accurate as the CPU in float32, but the GPU only supports float32: no float16, bfloat16, or float64. Below about 512, the CPU in float64 is both faster and far more accurate.

## Proposal for Canvas

**Packages used:** We're mainly using PyTorch, especially torch.linalg on both the CPU and the Mac GPU (MPS). We're timing everything with torch.utils.benchmark.Timer, which syncs the GPU before reading the clock, so MPS times don't come out too fast. For comparison, we're also using NumPy/SciPy, Julia's LinearAlgebra library, and our own hand-written QR, solve, and SVD code. We're using Matplotlib for the plots and Jupyter for the notebook.

**Target audience:** Our audience is people who use PyTorch for linear algebra on Apple Silicon Macs and want to know if the GPU is actually worth it. That includes ML and scientific computing people, plus the PyTorch developers who work on the MPS backend. It could also help other students in numerical methods classes see how precision and conditioning matter in a real library.

**Dissemination and sharing:** We're putting everything in a public GitHub repo with our notebook, benchmark scripts, plots and a README that sums up what we found. We'll share it on the PyTorch Forums (their Discourse). If we find something odd, like an MPS op that's slower or less accurate than it should be, we'll file an issue on the PyTorch GitHub with a reproduction script and our plots.

**Contribution and value:** We're comparing speed and accuracy when solving Ax = b across precisions, condition numbers, and matrix sizes, on CPU vs. GPU. torch.linalg only runs in float32 and float64 on the CPU and float32 only on MPS. So our bfloat16 and float16 results come from our own matmul-based solver. We're also comparing PyTorch to NumPy, Julia, and our own code, and finding the matrix size where the GPU starts winning. If we have time, we'll try mixed-precision iterative refinement. Some MPS behavior isn't clearly documented: its linear algebra kernels only take float32, and large SVDs quietly fall back to the CPU with just a one-time warning. We think laying this out clearly will help Mac users pick the right precision and device, and it could turn up real issues to report upstream.

**Preferred presentation date:** Dec 4.

## Idea

**Precision.** Computers round every number they store. The more bits a format uses, the less it will round:

| Format | About how many digits it keeps |
|--------|--------|
| float64 | 16 |
| float32 | 7 |
| float16 | 3 |
| bfloat16 | 2 |

**Condition number** The change in input for some matrices, even if it is just a small change, will result in a large change to the answer. The condition number measures how finicky this change is. The larger the condition number, the larger the difference will be in the answer. This comes from the matrix itself, not the computer.

**How to measure this error** There are two ways that this could be measured:
- Backward error: Plugs the answer into Ax - b, and asks "How close do you get to b?"
- Forward error: Asks "How close is your answer to the real answer?"

What we used was the rule that forward error roughly equals the condition number times the rounding error.

PyTorch's solver (LU with pivoting) always keeps the backward error tiny, so how far off your answer is depends on how touchy the matrix is and how precise the numbers are.

## What we did

**Test Matrices**: bench_solve.py builds each matrix as $A = U * diag(s) * V^T$. U and V are random rotations from a QR of a random matrix. s goes from 1 down to 1/κ on a log scale, such that the condition number is exactly κ. Then the true answer `x_true` is selected first and then b = A @ x_true is set, such that the real answer is always known and forward error can be measured.

**What varied between runs:**
- Matrix size: 64, 128, 256, 512, 1024, 2048, 4096
- Condition Number: 10, 1,000, 100,000, 10,000,000
- Precision: float16, bfloat16, float32, float64
- Device: CPU, and the Mac GPU (MPS) when there is one
- Solver: PyTorch's `torch.linalg.solve`, and our own hand-written solver for float 16, bfloat16, and float 32 up to size 1024.
- Random seed: 5 random seeds were used as generators for each matrix size such that one matrix doesn't decide the result

**Tracking Time:** We used PyTorch's `torch.utils.benchmark.Timer`, which repeats the solve for at least .2 seconds, reports the median, and waits for the GPU to finish before stopping the clock. We track only the first seed time, since it doesn't depend on which random matrix it is.

**Computers we ran on:** Two Apple M3 Pros, and an Apple M2 Max.

## How to run it
```bash
pip install -r requirements.txt
cd benchmarks/linalg_mps
python bench_solve.py
```

Run it from inside the folder, not from the top of the file structure.

The script figures out your chip and saves a CSV named after it in `results/`, for example `applem2maxTorch2.15.0.csv`. It works on Mac, Linux, and Windows. Without an Apple GPU, it will only test the CPU.

## Is the GPU faster?

![Speed vs. matrix size](figures/fig1_speed_vs_n.png)

| Matrix size | M2 Max CPU float32 | M2 Max GPU float32 | M3 Pro CPU float32 | M3 Pro GPU float32 |
|-------------|------|------|------|------|
| 64   | 0.022 | 0.829 | 0.018 | 0.595 |
| 256  | 0.197 | 2.897 | 0.163 | 1.667 |
| 1024 | 3.822 | 12.052 | 5.657 | 6.525 |
| 2048 | 23.680 | 27.295 | 48.246 | 17.707 |
| 4096 | 143.854 | 66.611 | 288.032 | 53.249 |

- Small matrices: the GPU is much slower. Every GPU call has a fixed startup cost of about half a millisecond or more, which is longer than the whole CPU solve.
- Crossover: the GPU starts winning between 1024 and 2048 on the M3 Pro, and between 2048 and 4096 on the M2 Max. At 4096, the GPU is faster on the M3 Pro than the M2 Max due to the M2 Max CPU being faster for bigger solves.
- float64 on the CPU costs on about 1.4-1.8x the time of float32.

## Accuracy of the GPU

![Forward error vs. condition number](figures/fig2_forward_error.png)

Forward error at size 1024, median of 5 seeds. These numbers were the same on both Apple GPUs

| Condition number | CPU float32 | GPU float32 | CPU float64 |
|------------------|-------------|-------------|-------------|
| 10 | 2.3e-05 | 1.1e-05 | 4.3e-14 |
| 1,000 | 1.0e-04 | 1.0e-04 | 1.9e-13 |
| 100,000 | 3.3e-03 | 3.4e-03 | 7.1e-12 |
| 10,000,000 | 0.18 | 0.19 | 3.5e-10 |

- CPU and GPU float32 are equally accurate for every size, the condition number, and the seed. The GPU was more accurate half the time and less accurate the other half.
- Error grows with the condition number in both precisions.
- Results barely depend on which random matrix

**Our own solver for size 1024:**

| Condition number | float16 | bfloat16 | float32 (ours, CPU) | float32 (ours, GPU) |
|------------------|---------|----------|---------------------|---------------------|
| 10 | 0.019 | 0.15 | 5.2e-06 | 2.5e-06 |
| 1,000 | 24 | 70 | 0.013 | 0.0035 |
| 100,000 | 1,100 | 150 | 82 | 15 |

- float16 and bfloat16 are only usable when the condition number is about 10. Their errors grow with larger condition numbers, and then at large enough like 1,000 they become useless.
- Our float32 Gram-Schmidt solver is far less accurate than PyTorch's float32 solver on finicky matrices. Gram-Schmidt QR loses accuracy much faster than the LU method LAPACK uses. This is a big reason PyTorch calls LAPACK instead.
- Our solver is more accurate on the GPU than on the CPU in float32, about 2-4x, for 95%-99% of the cases across all three Macs and all 5 seeds. So it's real, not luck. We think the GPU adds up long sums in a different order, which builds less of a rounding error than the CPU.

## Backward Error

![Backward error vs. condition number](figures/fig3_backward_error.png)

- Backward error stays flat no matter how large the condition number gets, while forward keeps growing. This shows the idea that was mentioned above: the solver does its job while the matrix is what makes answers wrong.
- Each precision sits near its own rounding error.
- PyTorch's Solver stays close to the float32 line on both the CPU and the GPU. Our Gram-Schmidt solver rises above it at a condition number of about 100,000, so it's less stable than PyTorch's LU.
  
## What PyTorch can't do

| Device | Precision | What PyTorch said |
|--------|-----------|-------------------|
| CPU | float16 | `NotImplementedError: "lu_cpu" not implemented for 'Half'` |
| CPU | bfloat16 | `NotImplementedError: "lu_cpu" not implemented for 'BFloat16'` |
| GPU | float16 | `RuntimeError: linalg.lu_factor(): MPS supports float32 and complex64 inputs, got Half` |
| GPU | bfloat16 | `RuntimeError: linalg.lu_factor(): MPS supports float32 and complex64 inputs, got BFloat16` |
| GPU | float64 | `TypeError: Cannot convert a MPS Tensor to float64 dtype as the MPS framework doesn't support float64. Please use float32 instead.` |
 
Other things we noticed:
- `solve_triangular`, `qr`, `svd`, `inv`, and `cholesky` also fail in float16 on the Mac GPU.
- `svd` on the Mac GPU moves to the CPU for matrices bigger than about 90 x 90, and only warns the first time.
- Matrix multiplication does work in float16 and bfloat16 on both, which is why our own solver is built from it.

PyTorch's docs already mention float64, but not that Mac GPUs' linear algebra only takes float32, or the SVD fallback. We asked to add this in [pytorch/pytorch#207200](https://github.com/pytorch/pytorch/issues/207200)

## Limitations we found

- Times come from one run per Mac, so they'll be different on other chips or macOS versions
- Our own solver loops in Python, so its time mostly shows Python being slow, rather than the precision. It also only goes up to size 1024
- We benchmarked solve only, but the SVD fallback is from what we saw while testing.

## Files

| File | What the file holds |
|------|------------|
| `bench_solve.py` | Main benchmark: builds the matrices, solves them, saves error and time to a CSV |
| `build_accuracy_plot.py` | Makes the float32 vs. float64 accuracy figure (CPU only) for our PyTorch docs proposal |
| `linalg_accuracy_images/accuracy_plot.png` | The figure that script makes |
| `analysis.ipynb` | Reads the CSVs and makes Plots 1-3 |
| `ERRORS.md` | Every error PyTorch gave us + other observations |
| `requirements.txt` | Packages to install (PyTorch pinned to 2.15.0) |
| `results/applem2maxTorch2.15.0.csv` | Results from an Apple M2 Max |
| `results/applem3proTorch2.15.0.csv` | Results from an Apple M3 Pro |
| `figures/` | The 3 graphs from `anaylsis.ipybn` |
| `README.md` | Current file that describes results and findings |
| `amdryzen55500uwithradeongraphicsTorch2.15.0.csv` (not used) | Results from an AMD Ryzen 5 5500U (Linux on WSL2, CPU only) |
