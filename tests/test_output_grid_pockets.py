"""Pocket traversal must be a permutation of complete cluster work groups."""

import itertools
import re

import pytest

from ayla.base.ir import Value
from ayla.gpu_dialect import (
    IndexAddOp, IndexConstantOp, IndexDivOp, IndexModOp, IndexMulOp, IndexType,
    PTXTemplateOp,
)
from ayla.output_grid import POCKET_ORDERS, pocket_coordinates, pocket_index_coordinates


def test_shape_candidates_clip_and_deduplicate_cluster_pockets():
    from ayla.output_grid import pocket_candidates

    assert pocket_candidates(1, 32) == []
    assert pocket_candidates(32, 1) == []
    assert pocket_candidates(2, 3) == [(2, 2), (2, 3)]
    assert (2, 8) in pocket_candidates(32, 32)
    assert (8, 2) in pocket_candidates(32, 32)




@pytest.mark.parametrize("fast", ["m", "n"])
@pytest.mark.parametrize("shape", [(1, 1), (1, 17), (19, 1), (13, 17), (32, 32)])
@pytest.mark.parametrize("pocket", [(1, 1), (2, 3), (8, 8), (64, 64)])
@pytest.mark.parametrize("order", POCKET_ORDERS)
def test_emitted_indices_visit_every_cluster_once(fast, shape, pocket, order):
    rows, columns = shape
    index = Value(name="work", type=IndexType())
    ops = []
    m, n = pocket_index_coordinates(index, rows, columns, pocket, ops, fast, order)
    visited = []
    for i in range(rows * columns):
        values = {index: i}
        for op in ops:
            args = [values[v] for v in op.operands]
            if isinstance(op, IndexConstantOp):
                value = op.attrs["value"]
            elif isinstance(op, PTXTemplateOp):
                if len(args) == 3:
                    outer, inner, extent = args
                    value = extent - 1 - inner if outer % 2 else inner
                elif len(args) == 2:
                    maximum = int(re.search(r"sub\.u32 [^,]+, (\d+),", op.template)[1])
                    value = maximum - args[1] if args[0] % 2 else args[1]
                else:
                    total, limit = map(int, re.findall(r", (\d+),?", op.template))
                    value = min(total - args[0], limit)
            else:
                a, b = args
                value = {
                    IndexAddOp: lambda: a + b,
                    IndexMulOp: lambda: a * b,
                    IndexDivOp: lambda: a // b,
                    IndexModOp: lambda: a % b,
                }[type(op)]()
            values[op.result()] = value
        coordinate = values[m], values[n]
        assert coordinate == pocket_coordinates(i, rows, columns, pocket, fast, order)
        visited.append(coordinate)
    assert set(visited) == set(itertools.product(range(rows), range(columns)))


@pytest.mark.parametrize("pocket", [(0, 8), (8,), (-1, 4), (True, 8), "8x8"])
def test_invalid_pockets_rejected(pocket):
    from ayla.gemm_collection.blackwell_tcgen05 import blackwell_tcgen05_gemm_module

    with pytest.raises(ValueError, match="output_grid_pocket"):
        blackwell_tcgen05_gemm_module(output_grid_pocket=pocket)


@pytest.mark.parametrize("extra", [
    dict(batch=2), dict(output_m_tiles_per_cta=2), dict(output_n_tiles_per_cta=2),
])
def test_pockets_reject_unsupported_batch_and_output_groups(extra):
    from ayla.gemm_collection.blackwell_tcgen05 import blackwell_tcgen05_gemm_module

    with pytest.raises(ValueError, match="output pockets"):
        blackwell_tcgen05_gemm_module(output_grid_pocket=(2, 2), **extra)


@pytest.mark.parametrize("extra", [
    dict(cta_group=1, output_grid_fast_axis="m"),
    dict(cta_group=1, output_grid_fast_axis="n"),
    dict(cta_group=2),
    dict(cta_group=2, cluster_n_ctas=2, cluster_dim=(4, 1, 1)),
    dict(cta_group=1, output_grid_size=8, reuse_tmem_allocation=True),
    dict(cta_group=2, output_grid_size=8, reuse_tmem_allocation=True),
    dict(cta_group=2, cluster_n_ctas=2, output_grid_size=12,
         cluster_dim=(4, 1, 1), reuse_tmem_allocation=True),
    dict(cta_group=2, cluster_n_ctas=2, output_grid_size=12,
         cluster_dim=(2, 2, 1), reuse_tmem_allocation=True),
    dict(cta_group=2, output_grid_pocket_order="n_serpentine"),
    dict(cta_group=2, output_grid_size=8, reuse_tmem_allocation=True,
         output_grid_pocket_order="m_serpentine"),
    dict(cta_group=2, output_grid_size=8, reuse_tmem_allocation=True,
         output_grid_pocket_order="m_inner_serpentine"),
    dict(cta_group=2, output_grid_size=8, reuse_tmem_allocation=True,
         output_grid_pocket_order="n_inner_serpentine"),
    dict(cta_group=1, output_grid_size=8, reuse_tmem_allocation=True,
         output_grid_pocket_order="n"),
])
@pytest.mark.parametrize("rolled", [False, True])
@pytest.mark.parametrize("rows", [640, 768])
def test_gpu_ragged_pockets_and_partial_cluster_waves(extra, rolled, rows):
    import torch
    from ayla.gemm_collection.blackwell_tcgen05 import blackwell_tcgen05_gemm_module
    from ayla.ptx_codegen import make_ptx_kernel
    from ayla.ptx_runtime import make_ptx_launcher
    from tests.testing_utils import check_gemm

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires Blackwell")
    config = dict(m=rows, n=520, k=256, dtype="f16", output_n_tile=64,
                  output_store="stmatrix", output_slices=2, output_store_buffers=2,
                  output_grid_pocket=(2, 3), allow_partial_tiles=True,
                  rolled_operand_pipeline=rolled, **extra)
    launch = make_ptx_launcher(make_ptx_kernel(blackwell_tcgen05_gemm_module(**config)))
    check_gemm(launch, rows, 520, 256, "f16", graph=True, runs=3, atol=0.125, rms=0.002)
