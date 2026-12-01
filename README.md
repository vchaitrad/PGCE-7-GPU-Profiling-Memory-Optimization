<div align="center">

# ⚡ GPU Profiling and Memory Transfer Optimization using CUDA and PyTorch

**Experiment 7 · PGC / CUDA Lab · Pageable vs Pinned Host Memory · Async Transfers · CUDA Streams · Perfetto Profiling**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14.1%2Bcu130-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-13.4-76B900?logo=nvidia&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-RTX%205060%20Ti-76B900?logo=nvidia&logoColor=white)
![Platform](https://img.shields.io/badge/OS-Windows-0078D6?logo=windows&logoColor=white)
![Profiler](https://img.shields.io/badge/Profiler-PyTorch%20Profiler%20%2B%20Perfetto-8A2BE2)

![Performance Comparison](comparison_graph.png)

</div>

---

## 📌 Introduction

Modern GPUs can perform enormous amounts of arithmetic, but a workload is only as fast as the way data reaches the GPU. When data lives in CPU (host) memory, it must first be copied across the PCIe bus into GPU (device) memory. If this copy is slow or blocks the GPU, the GPU sits idle.

This project profiles a GPU workload written in **PyTorch**, compares a **baseline** implementation (pageable host memory, blocking copies) against an **optimized** implementation (pinned host memory, asynchronous copies, CUDA streams, double buffering), and visualizes the difference with a comparison graph and **Perfetto** timeline traces.

---

## 🎯 Aim

To profile a GPU workload and demonstrate how host-to-device (H2D) memory transfer can be optimized using **pinned (page-locked) host memory**, **asynchronous data transfer** and **CUDA streams**, while verifying that the computed results remain unchanged.

---

## 📝 Abstract

A synthetic GPU workload was built in PyTorch. It transfers **4 batches** of a **16384 × 1024** float32 matrix from the CPU to the GPU. For each batch, it runs a chain of matrix multiplication, ReLU and element-wise operations (repeated **3 times**), then reduces the result to a vector that is returned to the CPU.

Two versions were evaluated on an **NVIDIA GeForce RTX 5060 Ti (16 GB)**. The **baseline** uses pageable host memory and synchronous `.to("cuda")` copies. The **optimized** version uses pinned host memory, `non_blocking=True` copies on a dedicated copy stream, a separate compute stream, CUDA events for synchronization, and two GPU-side buffers (double buffering).

Total execution time fell from **81.1 ms to 46.3 ms** (**1.75× speedup**, **42.91% reduction**). The profiler-measured H2D transfer time fell from **40.066 ms to 19.998 ms** (**50.09% reduction**). Matrix multiplication time stayed about the same (23.380 ms vs 24.724 ms), so the gain came from the data-transfer path, not from faster arithmetic. Both modes produced the identical checksum **84025096.0**, confirming correctness.

---

## 🧩 Objectives

1. Study the performance of a GPU workload with a profiler.
2. Compare **pageable** and **pinned** host memory for H2D transfers.
3. Optimize host-to-device transfers using **asynchronous copies** and **CUDA streams**.
4. Capture execution traces with the **PyTorch Profiler** and inspect them in **Perfetto**.
5. Visualize the baseline vs optimized difference with a comparison graph.
6. Verify that the optimization does not change the numerical output (checksum).

---

## 💻 Hardware and Software Requirements

| Component | Specification |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti |
| VRAM | 16 GB |
| CUDA | 13.4 |
| Python | 3.12 |
| PyTorch | 2.14.1+cu130 |
| Operating System | Windows |
| Other Python package | `matplotlib`, `numpy` (used by `graph.py`) |
| Browser | Any modern browser, for [ui.perfetto.dev](https://ui.perfetto.dev) |

---

## 🛠️ Technologies and Tools Used

| Tool | Purpose |
|---|---|
| **Python 3.12** | Programming language for the workload and graph |
| **PyTorch** | GPU tensor computation, streams, events, pinned memory |
| **`torch.profiler`** | Records CPU and CUDA activity and exports a Chrome-format trace |
| **CUDA** | GPU programming platform / runtime |
| **nvidia-smi** | Verifies GPU and driver |
| **nvcc** | Verifies the CUDA toolkit version |
| **Matplotlib / NumPy** | Generates the comparison graph |
| **Perfetto UI** | Visual timeline analysis of the exported traces |
| **PowerShell (`capture.ps1`)** | Saves screenshots of the active window into `screenshots/` |

---

## 📚 Introduction / Theory

### 1. GPU Profiling
GPU profiling means measuring *where time goes* during a GPU program: kernel execution, memory copies, launch overhead and idle gaps. The PyTorch Profiler records both CPU-side operations (e.g. `aten::mm`) and CUDA-side activity (kernels, `Memcpy HtoD`) and can export them as a trace for visual inspection.

### 2. Host-to-Device Data Transfer
The CPU and GPU have separate memories. Input data created on the CPU must be copied from **host RAM** to **GPU VRAM** over PCIe before the GPU can use it. This is called a host-to-device (H2D) transfer, shown as `Memcpy HtoD` in the profiler.

### 3. Pageable Memory
Normal host allocations are *pageable*: the OS may move their pages in and out of physical RAM. The GPU's DMA engine can only copy from memory that stays at a fixed physical address, so for a pageable source the CUDA driver must first stage the data through an internal pinned buffer. This extra step adds latency and generally prevents a truly asynchronous copy.

### 4. Pinned (Page-Locked) Memory
Pinned memory is locked in physical RAM and cannot be paged out. The GPU can read it directly by DMA, which removes the staging copy, usually gives higher transfer bandwidth, and is a requirement for copies that overlap with other GPU work. In PyTorch it is created with `tensor.pin_memory()` or `pin_memory=True`.

### 5. CUDA Asynchronous Transfers
An asynchronous copy returns control to the CPU immediately while the DMA engine performs the transfer in the background. In PyTorch this is `tensor.copy_(src, non_blocking=True)` and it is only truly asynchronous when the host source is **pinned**.

### 6. CUDA Streams
A CUDA stream is an ordered queue of GPU operations. Operations in the *same* stream run in order; operations in *different* streams may overlap. This experiment uses one stream for copies and another for compute, synchronized with CUDA events.

### 7. Matrix Multiplication Workload
Matrix multiplication (`aten::mm` → a cuBLAS/CUTLASS `sgemm` kernel in the profiler output) is the compute-heavy part of the workload. Each batch of shape `16384 × 1024` is multiplied by a `1024 × 1024` weight matrix, followed by ReLU, multiply and add, repeated for the configured number of repetitions.

### 8. Why Memory Transfer Optimization Matters
If the GPU waits for data, its compute units are idle. In this workload, H2D transfer takes about as long as the matrix multiplication itself, so transfer speed has a direct effect on total runtime. Faster, overlapped transfers therefore reduce end-to-end time without changing the math.

---

## 🔬 Experimental Methodology

1. Create a fixed weight matrix on the GPU (`torch.manual_seed(1)`, size `cols × cols`, scaled by `1/√cols`).
2. Create **4** host batches of shape `16384 × 1024`. In baseline mode they are normal pageable tensors; in optimized mode they are pinned with `.pin_memory()`.
3. Warm up the GPU (one transfer and one compute pass) so that start-up costs are excluded from timing.
4. Run the selected mode:
   - **Baseline:** for each batch → `x.to("cuda")` → compute → `.cpu()`.
   - **Optimized:** double-buffered async copy on a copy stream, compute on a separate compute stream, events for ordering, results written to a pinned output buffer.
5. Time the run with `time.perf_counter()` bracketed by `torch.cuda.synchronize()`.
6. Compute a **checksum** (sum of all outputs) to verify both modes give identical results.
7. Optionally wrap the run in `torch.profiler` and export `trace_<mode>.json`.
8. Plot the comparison with `graph.py` and inspect the traces in Perfetto.

**Workload configuration**

| Parameter | Value |
|---|---|
| Matrix dimensions (rows × cols) | 16384 × 1024 |
| Repetitions per batch | 3 |
| Actual batches processed | **4** |
| Data type | float32 |
| Per-batch size | 64 MiB (16384 × 1024 × 4 bytes) |
| Total H2D data | 256 MiB (4 batches) |

---

## 🗺️ Architecture / Workflow Diagram

```mermaid
flowchart TD
    A([Start]) --> B[Parse arguments<br/>--mode baseline / optimized<br/>--profile]
    B --> C[Create weights on GPU<br/>seed = 1]
    C --> D[Create 4 host batches<br/>16384 x 1024]
    D --> E{Mode?}
    E -- baseline --> F[Pageable host memory]
    E -- optimized --> G[Pinned host memory<br/>pin_memory]
    F --> H[Warm-up GPU]
    G --> H
    H --> I{--profile?}
    I -- yes --> J[Wrap run in torch.profiler]
    I -- no --> K[Run workload]
    J --> K
    K --> L{Mode?}
    L -- baseline --> M[Blocking x.to cuda<br/>Compute<br/>.cpu result]
    L -- optimized --> N[Copy stream: async H2D into<br/>double buffer]
    N --> O[Compute stream: matmul, relu,<br/>mul, add, sum]
    O --> P[Async copy result to<br/>pinned output]
    M --> Q[Synchronize and stop timer]
    P --> Q
    Q --> R[Compute checksum]
    R --> S[Print time, per-batch time, checksum]
    S --> T[Export trace_mode.json]
    T --> U[graph.py: comparison_graph.png]
    T --> V[Open trace in Perfetto UI]
    U --> W([Analyze and report])
    V --> W
```

---

## 🪟 Step-by-Step Procedure (Windows)

> Run all commands from the project folder in **Command Prompt**.

### Step 1: Check the GPU
```bat
nvidia-smi
```
Confirms the GPU (RTX 5060 Ti), driver and CUDA version are detected.

### Step 2: Check the CUDA toolkit
```bat
nvcc --version
```
Confirms the CUDA compiler / toolkit version (release 13.4).

### Step 3: Check Python and PyTorch
```bat
python -c "import torch; print('PyTorch:',torch.__version__); print('CUDA available:',torch.cuda.is_available()); print('GPU:',torch.cuda.get_device_name(0))"
```
Expected: `PyTorch: 2.14.1+cu130`, `CUDA available: True`, `GPU: NVIDIA GeForce RTX 5060 Ti`.

### Step 4: Run the baseline
```bat
python gpu_workload.py --mode baseline
```

### Step 5: Run the optimized version
```bat
python gpu_workload.py --mode optimized
```

### Step 6: Generate the profiler traces
```bat
python gpu_workload.py --mode baseline --profile
python gpu_workload.py --mode optimized --profile
```
Each command prints a profiler table and writes `trace_baseline.json` / `trace_optimized.json`.

### Step 7: Generate the comparison graph
```bat
python graph.py
```
Writes `comparison_graph.png`.

### Step 8: (Optional) Capture screenshots
```bat
powershell -ExecutionPolicy Bypass -File capture.ps1 baseline.png
```
Saves a screenshot of the active window into the `screenshots/` folder with the given file name.

### Step 9: Open and analyze traces in Perfetto
1. Open **https://ui.perfetto.dev** in a browser.
2. Click **Open trace file** in the left sidebar.
3. Select `trace_baseline.json` (and later `trace_optimized.json`).
4. Drag across a region of the timeline to select a range, then read the **Slices** table in the *Current Selection* panel.

---

## 🧠 Baseline and Optimized Approaches

### 🔴 Baseline
```python
for x in batches:
    x_gpu = x.to("cuda")          # pageable host memory, blocking copy
    y = compute(x_gpu, w, reps)   # matmul + relu + mul + add + sum
    results.append(y.cpu())       # blocking copy back
```
- Host tensors are ordinary **pageable** memory.
- `x.to("cuda")` goes through a driver staging buffer and blocks the CPU until the copy finishes.
- Transfer and compute happen one after another on the default stream, with no overlap.

### 🟢 Optimized
```python
copy_stream = torch.cuda.Stream()
compute_stream = torch.cuda.Stream()
# two GPU buffers + CUDA events (copied[], freed[]) for double buffering

with torch.cuda.stream(copy_stream):
    buffers[slot].copy_(x, non_blocking=True)    # async H2D from pinned memory
    copied[slot].record(copy_stream)

compute_stream.wait_event(copied[slot])
with torch.cuda.stream(compute_stream):
    y = compute(buffers[slot], w, reps)
    output[i].copy_(y, non_blocking=True)        # async copy to pinned output
    freed[slot].record(compute_stream)
```
- Host batches are **pinned**, enabling direct DMA transfers.
- Copies use `non_blocking=True` on a dedicated **copy stream**.
- Computation runs on a separate **compute stream**.
- **CUDA events** make compute wait for its copy, and make a copy wait until its buffer is free.
- **Two GPU buffers** let one batch be copied while another is being computed.
- Results are written to a **pinned output tensor** with asynchronous copies.

---

## 📂 Source Code Files and Their Roles

| File | Role |
|---|---|
| `gpu_workload.py` | Main experiment. Builds the workload, implements `run_baseline()` and `run_optimized()`, times execution, computes the checksum, and optionally profiles with `torch.profiler` and exports the Chrome trace. |
| `graph.py` | Builds the dark-themed comparison bar graph from the measured values and saves `comparison_graph.png` (300 dpi). Also prints speedup and reduction percentages. |
| `capture.ps1` | PowerShell helper that captures the active window and saves it as a PNG in `screenshots/` (file name passed as an argument). |
| `trace_baseline.json` | PyTorch Profiler trace (Chrome trace format) for the baseline run. |
| `trace_optimized.json` | PyTorch Profiler trace (Chrome trace format) for the optimized run. |
| `comparison_graph.png` | Generated baseline vs optimized graph. |
| `screenshots/` | Terminal, system-check and Perfetto screenshots. |

**Command-line options of `gpu_workload.py`**

| Option | Description | Default |
|---|---|---|
| `--mode {baseline,optimized}` | Required. Selects the implementation. | n/a |
| `--profile` | Enables the PyTorch Profiler and exports `trace_<mode>.json`. | off |
| `--batches` | Value that is printed as "Batch count" (see the note below). | 200 |
| `--rows` | Number of rows per batch. | 16384 |
| `--cols` | Number of columns per batch. | 1024 |
| `--reps` | Repetitions of the matmul chain per batch. | 3 |

> ⚠️ **Note on the batch count (4 vs 200).** The program prints `Batch count: 200` at start-up because that is the default value of `--batches`. However, in `main()` the host batches are created with a fixed `count=4`, so the `--batches` value is **not used** to create data. The experiment **actually processes 4 batches**, which is also what the result lines (`Batches: 4`, and time per batch = total time ÷ 4) are based on. All results in this report are for **4 batches**; no 200-batch run was performed.

---

## 📊 Performance Results Comparison

| Metric | Baseline | Optimized | Change |
|---|---:|---:|---:|
| Memory type | Pageable host memory | Pinned host memory | n/a |
| Total execution time | 0.0811 s (81.1 ms) | 0.0463 s (46.3 ms) | **−42.91%** |
| Time per batch | 20.271 ms | 11.563 ms | **−42.96%** |
| Actual processed batches | 4 | 4 | same |
| Host-to-device transfer | 40.066 ms | 19.998 ms | **−50.09%** |
| Matrix multiplication | 23.380 ms | 24.724 ms | ≈ +5.7% (similar) |
| Checksum | 84025096.0 | 84025096.0 | **identical** |

**Summary metrics**

| Metric | Value |
|---|---:|
| Speedup | **1.75×** |
| Overall execution time reduction | **42.91%** |
| Host-to-device transfer reduction | **50.09%** |

> The total execution time and time per batch come from the Python program (`time.perf_counter()` with `torch.cuda.synchronize()`). The H2D transfer and matrix multiplication times are CUDA-side totals from the PyTorch Profiler summary table (`Memcpy HtoD` and `aten::mm`).

**Derived transfer rate (approximate, calculated from the table above):** each batch is 64 MiB, so the baseline averages ≈ 10.0 ms per transfer (≈ 6.7 GB/s) and the optimized version ≈ 5.0 ms per transfer (≈ 13.4 GB/s).

---

## 📈 Performance Graph

<div align="center">

![Baseline vs Optimized Performance Comparison](comparison_graph.png)

</div>

### Graph Explanation and Discussion

- The **red bar (Baseline)** shows **81.1 ms** total execution time; the **green bar (Optimized)** shows **46.3 ms**.
- The annotation shows a **42.9% reduction** in execution time, and the footer summarizes the key metrics: **1.75× speedup**, **42.91% time reduction** and **50.09% H2D transfer reduction**.
- The H2D transfer time was roughly **halved** (40.066 ms → 19.998 ms) by using pinned memory with asynchronous copies. This is the largest single contributor to the speedup.
- **Matrix multiplication time did not improve** (23.380 ms → 24.724 ms). This is expected, because the same `sgemm` kernel does the same arithmetic. The optimization targets data movement, not compute.
- The total time dropped by about 34.8 ms, which is larger than the transfer-time saving of about 20 ms. This suggests that the optimized version also benefits from reduced blocking and overlap between copy and compute work. The saved time cannot be attributed exactly to each factor from these measurements alone.
- Identical checksums show the optimized pipeline computes exactly the same result.

---

## 🔍 Profiling Analysis Using Perfetto

The exported trace (`trace_baseline.json`) was opened in Perfetto UI. A time range was selected in the timeline, and the *Current Selection → Slices* table gave the following values.

| Perfetto metric (baseline, selected range) | Value |
|---|---:|
| Selected operations (slice count) | 95 |
| Total wall duration (sum) | 74.89 ms |
| Self duration (sum) | 37.63 ms |
| `cudaMemcpyAsync` | 11.57 ms |
| `aten::mm` | 841.6 µs |
| `aten::matmul` | 855.5 µs |

> ⚠️ **Important:** these numbers are measured only over the **selected timeline range** in Perfetto, not over the whole run. "Wall duration" sums also include nested (parent/child) slices, so they overlap and must not be read as a total runtime. They are **not comparable** to the **81.1 ms / 46.3 ms** total runtimes measured by the Python program, which cover the entire timed workload.

**Observations from the baseline trace**
- The CPU thread shows repeating `aten::to` → `aten::_to_copy` → `aten::copy_` → `cudaMemcpyAsync` blocks, one per batch.
- On the GPU stream, each `Memcpy HtoD (Pageable -> Device)` is followed by compute kernels. The transfer and the compute appear **one after another**, i.e. the GPU is not computing while the copy is in progress.
- Pageable H2D transfers occupy a large share of the timeline compared with the matrix multiplication kernels.

> No Perfetto screenshot of the optimized trace is included in this repository, so no Perfetto statistics are reported for the optimized run. `trace_optimized.json` is provided and can be opened in Perfetto in the same way. The PyTorch Profiler summary for the optimized run is shown in the screenshots section.

**PyTorch Profiler summary values (from terminal output)**

| Item | Baseline | Optimized |
|---|---:|---:|
| `Memcpy HtoD` | 40.066 ms (Pageable → Device) | 19.998 ms (Pinned → Device) |
| `aten::mm` (CUDA total) | 23.380 ms | 24.724 ms |
| Self CUDA time total | 76.246 ms | 58.009 ms |

---

## 🖼️ Screenshots

### GPU Information (`nvidia-smi`)
![GPU Information](screenshots/gpu_info.png)

### CUDA Version (`nvcc --version`)
![CUDA Version](screenshots/cuda_version.png)

### PyTorch Information
![PyTorch Information](screenshots/torch_info.png)

### Baseline Execution
![Baseline Execution](screenshots/baseline.png)

### Optimized Execution
![Optimized Execution](screenshots/optimized.png)

### Perfetto: Baseline Trace
![Perfetto Baseline Trace](screenshots/perfetto_baseline.png.jpeg)

---

## 🧾 Trace JSON Files

| File | Description |
|---|---|
| `trace_baseline.json` | Profiler trace of the baseline run (pageable memory). |
| `trace_optimized.json` | Profiler trace of the optimized run (pinned memory, streams). |

These are produced by `prof.export_chrome_trace()` and are stored in the **Chrome Trace Event JSON format**. They contain CPU operator events (`aten::*`), CUDA runtime calls (e.g. `cudaMemcpyAsync`), GPU kernel events, memcpy events, stream information and device properties.

**How to open them**
- **Perfetto UI (used in this experiment):** go to https://ui.perfetto.dev → *Open trace file* → select the JSON file.
- **Chrome / Edge tracing viewer:** open `chrome://tracing` and load the file.

The JSON traces can be regenerated at any time with `python gpu_workload.py --mode <baseline|optimized> --profile`.

---

## ✅ Result

The optimized implementation using **pinned host memory, asynchronous transfers and CUDA streams** processed the same 4 batches in **46.3 ms** compared with **81.1 ms** for the baseline, a **1.75× speedup** and a **42.91% reduction** in execution time. Profiled host-to-device transfer time dropped by **50.09%** (40.066 ms → 19.998 ms). The checksum was **identical (84025096.0)** in both modes, so the optimization did not change the computed output.

---

## 🏁 Conclusion

GPU profiling showed that host-to-device data transfer was a major part of the baseline execution time, comparable to the matrix multiplication itself. Replacing pageable memory with pinned memory, using non-blocking copies, and separating copy and compute into different CUDA streams with double buffering substantially reduced transfer time and total runtime, while matrix multiplication time stayed essentially unchanged.

The result confirms that, for workloads where data movement is significant, optimizing memory transfers can improve end-to-end performance without altering results.

**Limitations**
- Only **4 batches** were processed; the speedup is specific to this small workload, this GPU and this configuration and may differ for other sizes or hardware.
- The `--batches` option (default 200) is printed but not used to build the data; the actual count is fixed at 4 in the code.
- The reported figures come from the runs whose profiler output is shown in the screenshots, so profiler overhead may have influenced absolute timings.
- Results come from a single run per mode; repeated runs with averaging would give stronger statistical confidence.
- Perfetto numbers are for a selected timeline range of the **baseline** trace only and are not whole-run totals. No Perfetto statistics are reported for the optimized trace.

---

## 🎓 Learning Outcomes

- Understood how host-to-device transfers work and why they can limit GPU performance.
- Learned the difference between **pageable** and **pinned** host memory.
- Applied **asynchronous copies**, **CUDA streams** and **CUDA events** in PyTorch.
- Learned to use the **PyTorch Profiler** and to export Chrome-format traces.
- Learned to read GPU timelines in **Perfetto** and distinguish selected-range metrics from total runtime.
- Learned to validate an optimization using an identical output **checksum**.
- Practiced honest reporting of results, including limitations and discrepancies.

---

## 🚀 Future Improvements

- Process many more batches (and make `--batches` actually control the number of batches) for steadier measurements.
- Repeat each experiment several times and report mean and standard deviation.
- Collect timings with and without the profiler to quantify profiler overhead.
- Add a Perfetto analysis of the optimized trace and compare copy/compute overlap visually.
- Sweep batch size and matrix dimensions to study how the benefit scales.
- Experiment with more buffers or streams and with pinned-memory pooling.
- Compare with Nsight Systems / Nsight Compute for deeper kernel-level insight.
- Try mixed precision (FP16/BF16) to reduce both transfer volume and compute time.

---

## 🗂️ Repository Structure

```text
Experiment_7_GPU_Profiling/
│
├── gpu_workload.py          # Baseline and optimized GPU workload + profiler
├── graph.py                 # Generates the comparison graph
├── capture.ps1              # PowerShell screenshot helper
├── comparison_graph.png     # Baseline vs optimized performance graph
├── trace_baseline.json      # PyTorch Profiler trace (baseline)
├── trace_optimized.json     # PyTorch Profiler trace (optimized)
├── README.md                # Project documentation
│
└── screenshots/
    ├── setup.png                    # Environment setup screenshot
    ├── gpu_info.png                 # nvidia-smi output
    ├── cuda_version.png             # nvcc --version output
    ├── torch_info.png               # PyTorch / CUDA check
    ├── baseline.png                 # Baseline run and profiler output
    ├── optimized.png                # Optimized run and profiler output
    └── perfetto_baseline.png.jpeg   # Perfetto analysis of baseline trace
```

---

## 📖 References / Tools

- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html), including `torch.cuda.Stream`, `torch.cuda.Event` and CUDA semantics
- [PyTorch Profiler](https://pytorch.org/docs/stable/profiler.html)
- [PyTorch CUDA Semantics and Pinned Memory Notes](https://pytorch.org/docs/stable/notes/cuda.html)
- [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [NVIDIA System Management Interface (`nvidia-smi`)](https://developer.nvidia.com/system-management-interface)
- [Perfetto Trace Viewer](https://ui.perfetto.dev)
- [Matplotlib Documentation](https://matplotlib.org/stable/)
