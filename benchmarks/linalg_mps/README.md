# Summary of our findings here:

We tested how well pytorch solves Ax = b on Macs. We wanted to know two things: how much accurarcy you lose when you use less precise numbers, and whether the Mac's GPU is acutally faster than its CPU.

The result: 


## Propsal for Canvas

**Packages used:** We're mainly using PyTorch, especially torch.linalg on both the CPU and the Mac GPU (MPS). We're timing everything with torch.utils.benchmark.Timer, which syncs the GPU before reading the clock, so MPS times don't come out too fast. For comparison we're also using NumPy/SciPy, Julia's LinearAlgebra library, and our own hand-written QR, solve and SVD code. We're using Matplotlib for the plots and Jupyter for the notebook.

**Target audience:** Our audience is people who use PyTorch for linear algebra on Apple Silicon Macs and want to know if the GPU is actually worth it. That includes ML and scientific computing people, plus the PyTorch developers who work on the MPS backend. It could also help other students in numerical methods classes see how precision and conditioning matter in a real library.

**Dissemination and sharing:** We're putting everything in a public GitHub repo with our notebook, benchmark scripts, plots and a README that sums up what we found. We'll share it on the PyTorch Forums (their Discourse). If we find something odd, like an MPS op that's slower or less accurate than it should be, we'll file an issue on the PyTorch GitHub with a reproduction script and our plots.

**Contribution and value:** We're comparing speed and accuracy when solving Ax = b across precisions, condition numbers and matrix sizes, on CPU vs. GPU. torch.linalg only runs in float32 and float64 on the CPU and float32 only on MPS. So our bfloat16 and float16 results come from our own matmul-based solver. We're also comparing PyTorch to NumPy, Julia and our own code, and finding the matrix size where the GPU starts winning. If we have time, we'll try mixed-precision iterative refinement. Some MPS behavior isn't clearly documented: its linear algebra kernels only take float32, and large SVDs quietly fall back to the CPU with just a one-time warning. We think laying this out clearly will help Mac users pick the right precision and device, and it could turn up real issues to report upstream.

**Preferred presentation date:** Dec 4.

## Idea

**Precision.** computers round every number they store . The more bits a format uses the less it will round:

| Format | About how many digits it keeps |
|--------|--------|
| float64 | 16 |
| float32 | 7 |
| float16 | 3 |
| bfloat16 | 2 |

**Condition number** The change in input for some matrices, even if it is just a small change will result in a large change to the answer. The condition number measures how finicky this change is. The larger the condition number the larger the difference will be in the answer. This comes from the matrix itself not the computer.

**How to measure this error** There are two ways that this could be measured:
- Backward error: Plugs the answer into Ax - b, and asks "how close do you get to b?"
- Forward error: Asks "how close is your answer to the real answer?"

What we used was the rule that foward error roughly equals condition number times rounding error.

PyTorch's solver (LU with pivoting) always keeps the backward error tiny, so how far off your answer is depends on how touchy the matrix is and how precise the numbers are.

## What we did

**Test Matrices**: bench_solve.py builds each matrix as $A = U * diag(s) * V^T$. U and V are random rotations from a QR of a random matrix. s goes from 1 down to 1/κ on a log scale, such that the condition number is exactly κ. Then the true answer `x_true` is selected first and then b = A @ x_true is set, such that the real answer is always known and foward error can be measured.

**What varied between runs:**
- Matrix size: 64, 128, 256, 512, 1024, 2048, 4096
- Condition Number: 10, 1,000, 100,000, 10,000,000
- Precision: float16, bfloat16, float32, float64
- Device: CPU, and the Mac GPU (MPS) when there is one
- Solver: PyTorch's `torch.linalg.solve`, and our own hand written solver for float 16, bfloat16, and float 32 up to size 1024.
- Random seed: 5 random seeds were generator for each matrix size such that one matrix doesn't decide the result

**Tracking Time:** We used PyTorchs `torch.utils.benchmark.Timer`, which repeats the solve for at least .2 seconds, reports the median, and waits for the GPU to finish before stopping the clock. Only the first seed time is tracked as the time does not depend on which random matrix it is.

**Computers we ran on:** Two Apple M3 Pros, and an Apple M2 Max.

## How to run it
```bash
pip install -r requirements.txt
cd benchmarks/linalg_mps
python bench_solve.py
```

Run it from inside the folder, not the from the top of the file structure.

The script figures out your chip and saves a CSV named after it in this folder, for example `applem2maxTorch2.15.0.csv`. It works on Mac, Linux and Windows. Without an Appe GP it will only test the CPU.

## Is the GPU faster?

[Insert plot 2 from analysis.ipybn]

| Matrix size | M2 Max CPU float32 | M2 Max GPU float32 | M3 Pro CPU float32 | M3 Pro GPU float32 |
|-------------|------|------|------|------|
| 64   | 0.022 | 0.829 | 0.018 | 0.595 |
| 256  | 0.197 | 2.897 | 0.163 | 1.667 |
| 1024 | 3.822 | 12.052 | 5.657 | 6.525 |
| 2048 | 23.680 | 27.295 | 48.246 | 17.707 |
| 4096 | 143.854 | 66.611 | 288.032 | 53.249 |

- Small matrices: the GPU is much slower. Every GPU call has a fixed startup cost of about half a millisecond or more, which is longer than the whole CPU solve.
- Crossover: the GPU starts winning between 1024 and 2048 on the M3 Pro, and between 2048 and 4096 on the M2 Max. At 4096 the GPU is faster on the M3 Pro than the M2 max due to the M2 Max CPU being faster for bigger solves.
- float64 on the CPU costs on about 1.4-1.8x the time of float32.

## Accuracy of the GPU

[Plot 1 from anayliss.ipybn here]

Foward error at the size 1024, median of 5 seeds. These numbers were the same on both Apple GPU's

| Condition number | CPU float32 | GPU float32 | CPU float64 |
|------------------|-------------|-------------|-------------|
| 10 | 2.3e-05 | 1.1e-05 | 4.3e-14 |
| 1,000 | 1.0e-04 | 1.0e-04 | 1.9e-13 |
| 100,000 | 3.3e-03 | 3.4e-03 | 7.1e-12 |
| 10,000,000 | 0.18 | 0.19 | 3.5e-10 |

- CPU and GPU float32 are equally accurate for every size, the condition number, and the seed. The GPU was more accurate half that time and less accurate the other half.
- Error grows with the condition number in both precisions.
- Backward error stays tiny in most places, which is what a good solver should do.
- Results barely depend on which random matrix

**Our own solver for size 1024:**

| Condition number | float16 | bfloat16 | float32 (ours, CPU) | float32 (ours, GPU) |
|------------------|---------|----------|---------------------|---------------------|
| 10 | 0.019 | 0.15 | 5.2e-06 | 2.5e-06 |
| 1,000 | 24 | 70 | 0.013 | 0.0035 |
| 100,000 | 1,100 | 150 | 82 | 15 |

- float16 and bfloat16 are only usable when the condition number is about 10. There error grow with the larger condition numbers, and then at large enough like 1,000 they become useless.
- Our float32 Gram-Schmidt solver is far less accurate than PyTorch's float32 solver on finickey matrices. Gram-Schmidt QR loses accuracy much faster than the LU method LAPACK uses. This is a big reason PyTorch calls LAPACK instead.
- Our solver is more accurate on the GPU than on the CPU in float32, about 2-4x, for 95%-99% of the cases across all three Macs and all 5 seeds. So it's real, not luck. We think the GPU adds up long sums in a different order, which builds less of a rounding error than the CPU.

## Speed vs. accuracy

[Plot 3 fom analysis.ipybn]

## Still to come (Optional and more for fun as this does not add to the community)

- float 16 and bloat16 results from our own solver 
- PuTorch vs NumPy, Julia and our class code
- Mixed-precision iterative refinement

## What Pytorch can't do

## Limitations

## Files
