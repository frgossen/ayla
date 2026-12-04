`output_grid_pocket=(pm, pn)` visits nearby output clusters together, allowing repeated operand reads to reuse cache contents. The permutation operates on whole logical clusters, preserving native CTA pairs and multicast recipients. Final pockets are compact: ragged dimensions add no output work. The option preserves the existing default traversal when omitted.

`output_grid_pocket_order` selects the outer traversal; the supported orders are M-first, N-first and their outer/inner serpentine variants. Initially, pockets require one output tile per CTA and unbatched GEMMs. Ordinary, fixed-grid and standalone rolled operand schedules are supported. This change does not enable physical L2 ownership or alter the production routing table.

For example:

```python
module = blackwell_tcgen05_gemm_module(
    m=16384, n=4096, k=4096, dtype="bf16", cta_group=2,
    output_store="stmatrix", output_slices=2, output_store_buffers=2,
    output_grid_pocket=(2, 8),
)
```

B200 qualification compared identical flattened launch dimensions and GEMM geometry. A 2x8 pocket reduced latency by 3.77% cold / 2.03% warm on 16384x4096x4096, and 3.24% cold / 2.05% warm on 8192x3072x4096. Pockets remain an option because warm/cold preferences can differ. `python -m benchmarks.benchmark_output_grid_pockets --flat-grid --groups 2 --shapes 16384x4096x4096 8192x3072x4096 --rounds 60 --repeats 3` reproduces the comparison. Tests check complete permutations, ragged clusters, physical cluster shapes, graph replay and changing inputs.
