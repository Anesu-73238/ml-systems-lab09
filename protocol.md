# Benchmark protocol (written before measuring)

**Workload:** single-sample (batch 1) inference of the Fashion-MNIST BaselineCNN, weights from `models/baseline.pt`, fp32, eval mode, `torch.no_grad()`.

**Metrics:** latency percentiles (p50, p95, p99) in ms, and throughput (samples/s).

**Parameters:** warm-up 10 runs (discarded from percentiles, but cold-start recorded separately), 100 timed repetitions, seed 42, fixed random input.

**Timer:** `time.perf_counter()` around the forward pass only (no data loading).

**Controlled conditions:** laptop plugged in, power mode set to best performance, all other apps closed, no background downloads or updates, same Python environment for all runs.

**Environment to record:** CPU model, core and thread count, RAM, OS, Python, torch and onnxruntime versions, thread count used.

**Variation:** each configuration is repeated 5 times; run-to-run variation is the spread of the p50 across those runs.

**Comparison rule (step 7):** a difference between runtimes is real only if it exceeds the run-to-run spread.

**Known limitations:** Windows scheduling noise, thermal throttling, CPU boost clocks.

**Amendment (after measuring):** Run 1 was the first process after setup (cold file cache and idle CPU: p50 1.418 ms, first call 72 ms). It is reported but excluded from the run-to-run spread. Two extra runs (6, 7) were added so 6 valid runs (2-7) remain.


**Note (step 7):** PyTorch and ONNX Runtime both used 14 threads. Run 0 of each was discarded as warm-up and the runtime order alternated between runs.
