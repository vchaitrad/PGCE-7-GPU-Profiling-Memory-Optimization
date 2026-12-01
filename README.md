\# Experiment 7: GPU Profiling and Memory Transfer Optimization



\## 1. Objective

To profile GPU workloads and compare baseline and optimized execution using GPU memory transfer optimization, pinned memory, asynchronous operations, and CUDA streams.



\## 2. Hardware and Software Requirements



\- \*\*GPU:\*\* NVIDIA GeForce RTX 5060 Ti

\- \*\*VRAM:\*\* 16 GB

\- \*\*CUDA:\*\* 13.4

\- \*\*Python:\*\* 3.12

\- \*\*PyTorch:\*\* 2.14.1+cu130

\- \*\*Operating System:\*\* Windows



\## 3. Experimental Methodology



\### Baseline Mode

\- Pageable host memory

\- Blocking CPU-to-GPU data transfers

\- Conventional workload execution



\### Optimized Mode

\- Pinned host memory

\- Asynchronous host-to-device transfers

\- CUDA streams

\- Optimized data transfer handling



\## 4. Workload Configuration



\- Matrix dimensions: 16384 × 1024

\- Repetitions: 3

\- Actual processed batches: 4

\- GPU workload: Matrix multiplication and element-wise operations

\- Profiling: PyTorch Profiler



\## 5. Experimental Results



| Metric | Baseline | Optimized |

|---|---:|---:|

| Total execution time | 81.1 ms | 46.3 ms |

| Time per batch | 20.271 ms | 11.563 ms |

| H2D transfer time | 40.066 ms | 19.998 ms |

| Matrix multiplication | 23.380 ms | 24.724 ms |

| Output checksum | 84025096.0 | 84025096.0 |



\## 6. Performance Analysis



\- Speedup: \*\*1.75×\*\*

\- Execution time reduction: \*\*42.91%\*\*

\- Host-to-device transfer reduction: \*\*50.09%\*\*

\- Output checksum remained identical in both modes.



Pinned memory and asynchronous transfer techniques reduced memory transfer overhead. Matrix multiplication time remained similar between the two modes. The improvement mainly came from reducing data transfer overhead.



\## 7. Performance Comparison Graph



!\[GPU Performance Comparison](comparison\_graph.png)



\## 8. Profiling Results



The PyTorch Profiler was used to inspect CPU and CUDA operations.



Important operations:



\- `aten::matmul` / `aten::mm` – matrix multiplication

\- `Memcpy HtoD` – CPU-to-GPU data transfer

\- `aten::add` – addition

\- `aten::mul` – multiplication

\- `aten::relu` – activation

\- `aten::sum` – reduction



Trace files:



\- `trace\_baseline.json`

\- `trace\_optimized.json`



\## 9. Screenshots



\### GPU Information

!\[GPU Information](screenshots/gpu\_info.png)



\### CUDA Version

!\[CUDA Version](screenshots/cuda\_version.png)



\### PyTorch Information

!\[PyTorch Information](screenshots/torch\_info.png)



\### Baseline Execution

!\[Baseline Results](screenshots/baseline.png)



\### Optimized Execution

!\[Optimized Results](screenshots/optimized.png)



\## 10. Conclusion



GPU profiling helped identify host-to-device memory transfer as a major part of workload execution time. By using pinned memory and asynchronous transfer techniques, the optimized implementation achieved a 1.75× speedup and reduced total execution time by approximately 42.91%.



The experiment demonstrates that GPU memory transfer optimization can improve overall workload performance while maintaining computational correctness.



