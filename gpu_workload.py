import argparse
import math
import time
import torch
import torch.profiler


def make_weights(n):
    torch.manual_seed(1)
    w = torch.randn(n, n, device="cuda")
    return w / math.sqrt(n)


def make_host_batches(rows, cols, pinned, count=4):
    batches = []
    for _ in range(count):
        x = torch.randn(rows, cols)
        if pinned:
            x = x.pin_memory()
        batches.append(x)
    return batches


def compute(x, w, reps):
    y = x
    for _ in range(reps):
        y = y @ w
        y = torch.relu(y)
        y = y.mul(0.5).add(1.0)
    return y.sum(dim=1)


def run_baseline(batches, w, reps):
    results = []
    torch.cuda.synchronize()
    start = time.perf_counter()

    for x in batches:
        x_gpu = x.to("cuda")
        y = compute(x_gpu, w, reps)
        results.append(y.cpu())

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return results, elapsed


def run_optimized(batches, w, reps, rows, cols):
    copy_stream = torch.cuda.Stream()
    compute_stream = torch.cuda.Stream()

    buffers = [
        torch.empty(rows, cols, device="cuda"),
        torch.empty(rows, cols, device="cuda")
    ]

    copied = [torch.cuda.Event() for _ in range(2)]
    freed = [torch.cuda.Event() for _ in range(2)]

    for event in freed:
        event.record(compute_stream)

    output = torch.empty(
        len(batches), rows,
        dtype=torch.float32,
        pin_memory=True
    )

    torch.cuda.synchronize()
    start = time.perf_counter()

    for i, x in enumerate(batches):
        slot = i % 2

        copy_stream.wait_event(freed[slot])

        with torch.cuda.stream(copy_stream):
            buffers[slot].copy_(x, non_blocking=True)
            copied[slot].record(copy_stream)

        compute_stream.wait_event(copied[slot])

        with torch.cuda.stream(compute_stream):
            y = compute(buffers[slot], w, reps)
            output[i].copy_(y, non_blocking=True)
            freed[slot].record(compute_stream)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    results = [output[i].clone() for i in range(len(batches))]
    return results, elapsed


def profile_run(mode, batches, w, reps, rows, cols):
    activities = [
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA
    ]

    with torch.profiler.profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True
    ) as prof:

        if mode == "baseline":
            results, elapsed = run_baseline(batches, w, reps)
        else:
            results, elapsed = run_optimized(
                batches, w, reps, rows, cols
            )

    prof.export_chrome_trace(f"trace_{mode}.json")

    checksum = sum(r.sum().item() for r in results)

    print("\n===== PROFILING RESULTS =====")
    print("Mode:", mode)
    print("Batches:", len(batches))
    print("Total time:", round(elapsed, 4), "seconds")
    print("Time per batch:", round(elapsed / len(batches) * 1000, 3), "ms")
    print("Checksum:", checksum)

    print("\nProfiler operations:")
    print(prof.key_averages().table(
        sort_by="cuda_time_total",
        row_limit=15
    ))

    print(f"\nTrace saved: trace_{mode}.json")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["baseline", "optimized"],
        required=True
    )

    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--batches", type=int, default=200)
    parser.add_argument("--rows", type=int, default=16384)
    parser.add_argument("--cols", type=int, default=1024)
    parser.add_argument("--reps", type=int, default=3)

    args = parser.parse_args()

    print("GPU:", torch.cuda.get_device_name(0))
    print("Mode:", args.mode)
    print("Batch count:", args.batches)
    print("Matrix:", args.rows, "x", args.cols)
    print("Repetitions:", args.reps)

    w = make_weights(args.cols)

    batches = make_host_batches(
        args.rows,
        args.cols,
        pinned=(args.mode == "optimized"),
        count=4
    )

    print("\nWarming up GPU...")
    test = batches[0].to("cuda")
    compute(test, w, 1)
    torch.cuda.synchronize()

    if args.profile:
        profile_run(
            args.mode,
            batches,
            w,
            args.reps,
            args.rows,
            args.cols
        )
    else:
        if args.mode == "baseline":
            results, elapsed = run_baseline(
                batches, w, args.reps
            )
        else:
            results, elapsed = run_optimized(
                batches, w, args.reps,
                args.rows, args.cols
            )

        checksum = sum(r.sum().item() for r in results)

        print("\n===== RESULTS =====")
        print("Total time:", round(elapsed, 4), "seconds")
        print(
            "Time per batch:",
            round(elapsed / len(batches) * 1000, 3),
            "ms"
        )
        print("Checksum:", checksum)


if __name__ == "__main__":
    main()