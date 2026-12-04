"""Compare cluster pocket orders on identical MM inputs and launch schedules.

Run with ``pixi run python -m benchmarks.benchmark_output_grid_pockets``.
Cold samples flush 256 MiB before one captured launch. Warm samples average
eight launches. Variant order rotates each round; operands are shared.
"""

import argparse
import json
import math
import statistics
from pathlib import Path

import torch

from ayla.gemm_collection.blackwell_tcgen05 import (
    blackwell_tcgen05_gemm_module, select_blackwell_square_schedule,
)
from ayla.ptx_codegen import make_ptx_kernel
from ayla.ptx_runtime import make_ptx_launcher
from benchmarks.common import _capture_timed_launches


SHAPES = [(512, 4096, 4096), (1024, 8192, 4096), (4096, 4096, 4096),
          (8192, 8192, 8192), (4096, 16384, 4096), (16384, 4096, 4096),
          (8192, 3072, 4096)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shapes", nargs="+", help="MxNxK, e.g. 8192x8192x8192")
    parser.add_argument("--rounds", type=int, default=80)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--grid", type=int)
    parser.add_argument("--flat-grid", action="store_true",
                        help="use an identical flat full-size launch for raster and pockets")
    parser.add_argument("--groups", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--square-heuristic", action="store_true",
                        help="compare the existing measured square schedule (use --groups 1)")
    parser.add_argument("--output", type=Path,
                        default=Path(".benchmarks/output_grid_pockets.json"))
    args = parser.parse_args()
    if args.rounds < 3 or args.repeats < 1:
        parser.error("requires at least three rounds and one repeat")
    if args.flat_grid and (args.grid is not None or args.square_heuristic):
        parser.error("--flat-grid requires no --grid or --square-heuristic")
    shapes = [tuple(map(int, s.split("x"))) for s in args.shapes] if args.shapes else SHAPES
    if args.square_heuristic and (args.groups != [1] or args.grid is not None
                                 or any(m != n or n != k for m, n, k in shapes)):
        parser.error("square heuristic requires square shapes, --groups 1 and no --grid")
    flush = torch.zeros(256 * 1024 * 1024 // 4, device="cuda")
    if flush.numel() * flush.element_size() < 2 * torch.cuda.get_device_properties(0).L2_cache_size:
        parser.error("flush must cover twice the GPU L2")
    records = []
    for m, n, k in shapes:
        torch.manual_seed(20261120)
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        out = torch.empty(m, n, device="cuda", dtype=a.dtype)
        reference = torch.mm(a, b.T).float()
        variants = []
        for group in args.groups:
            for pocket in (None, (2, 2), (4, 4), (8, 8), (2, 8), (8, 2)):
                config = dict(m=m, n=n, k=k, dtype="bf16", cta_group=group,
                    output_n_tile=256, operand_stages=3, output_store="stmatrix",
                    output_slices=2, output_store_buffers=2, output_grid_size=args.grid,
                    reuse_tmem_allocation=args.grid is not None,
                    output_grid_pocket=pocket, allow_partial_tiles=True)
                if args.square_heuristic:
                    config = dict(m=m, n=n, k=k, dtype="bf16",
                        **select_blackwell_square_schedule(m),
                        output_grid_pocket=pocket)
                if args.flat_grid:
                    config["output_grid_size"] = (
                        math.ceil(m / (128 * group)) * group * math.ceil(n / 256)
                    )
                kernel = make_ptx_kernel(blackwell_tcgen05_gemm_module(**config))
                launch = make_ptx_launcher(kernel)
                out.fill_(float("nan"))
                launch(a, b, out)
                torch.cuda.synchronize()
                rms = ((out.float() - reference).square().mean()
                       / reference.square().mean()).sqrt().item()
                if not torch.isfinite(out).all() or rms > 0.002:
                    raise AssertionError((config, rms))
                variants.append((group, pocket, launch, kernel, rms, config))
        measured_modes = {}
        for mode, iters in (("cold", 1), ("warm", 8)):
            calls = []
            for _, _, launch, _, _, _ in variants:
                def call(*tensors, launch=launch, iters=iters):
                    for _ in range(iters):
                        launch(*tensors)
                calls.append(call)
            measured_modes[mode] = _capture_timed_launches(calls, (a, b, out)), iters
        for repeat in range(args.repeats):
            for mode in ("cold", "warm"):
                samples = [[] for _ in variants]
                measured, iters = measured_modes[mode]
                for round_index in range(args.rounds + 10):
                    for offset in range(len(variants)):
                        i = (offset + round_index + repeat) % len(variants)
                        if mode == "cold":
                            flush.add_(1)
                        measured.graphs[i].replay()
                        torch.cuda.synchronize()
                        if round_index >= 10:
                            ns = (measured.timestamps[1] - measured.timestamps[0]).item()
                            if ns <= 0:
                                raise AssertionError("invalid GPU timestamp interval")
                            samples[i].append(ns / 1e6 / iters)
                for i, (group, pocket, _, kernel, rms, config) in enumerate(variants):
                    median = statistics.median(samples[i])
                    baseline = statistics.median(samples[next(
                        j for j, v in enumerate(variants) if v[0] == group and v[1] is None
                    )])
                    record = dict(m=m, n=n, k=k, cta_group=group, pocket=pocket,
                        grid=config.get("output_grid_size"), configuration=config,
                        mode=mode, repeat=repeat, median_ms=median,
                        speedup=baseline / median, relative_rms=rms,
                        ptx_bytes=len(kernel.ptx), gpu=torch.cuda.get_device_name(),
                        torch_version=torch.__version__, samples_ms=samples[i])
                    records.append(record)
                    print(f"{m}x{n}x{k} group={group} pocket={pocket} {mode} "
                          f"repeat={repeat} {median * 1000:.2f} us {baseline / median:.3f}x",
                          flush=True)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(records, indent=2) + "\n")
        del measured, measured_modes, variants, reference, a, b, out
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
