import math
from types import SimpleNamespace

import pytest

from ayla.base.ir import find_ops_of_type
from ayla.gemm_jit import (
    _DEFAULTS,
    _module,
    _seed,
    GemmScheduleSeed,
    gemm_jit_compiler,
    prepare_gemm_launcher,
    select_gemm_schedule,
)
from ayla.gemm_schedule_table import CONFIGS, SCHEDULES
from ayla.gpu_dialect import MatmulOp


def test_measured_shape_selects_its_winner():
    [((batch, m, n, k), seeds)] = list(SCHEDULES["mm", "bfloat16"].items())[:1]
    schedule = select_gemm_schedule("mm", "bfloat16", m, n, k, batch)
    assert schedule is not None
    assert schedule.adaptations == ()
    assert schedule.source_shape == (m, n, k)
    assert all(
        schedule.captured_config[key] == value
        for key, value in CONFIGS[seeds[0]].items()
    )


def test_selector_reaches_fifteenth_candidate(monkeypatch):
    from ayla import gemm_jit

    shape = (1, 128, 128, 256)
    incumbent = select_gemm_schedule("mm", "bfloat16", *shape[1:])
    legal = incumbent.captured_config
    tile = incumbent.builder_config["output_n_tile"] * incumbent.builder_config["output_n_tiles_per_cta"]
    n_grid = (shape[2] + tile - 1) // tile
    # A cluster larger than the N grid fails layout admission.
    configs = [dict(legal, cluster_n_ctas=n_grid + 1) for _ in range(14)] + [legal]
    monkeypatch.setattr(gemm_jit, "CONFIGS", configs)
    monkeypatch.setattr(gemm_jit, "SCHEDULES", {("mm", "bfloat16"): {shape: tuple(range(15))}})
    seed = select_gemm_schedule("mm", "bfloat16", *shape[1:])
    assert seed is not None
    assert seed.captured_config.get("cluster_n_ctas", 1) == legal.get("cluster_n_ctas", 1)


def test_unmeasured_shape_borrows_a_legal_nearby_schedule():
    assert (1, 4100, 4096, 4096) not in SCHEDULES["mm", "float16"]
    schedule = select_gemm_schedule("mm", "float16", 4100, 4096, 4096)
    assert schedule is not None
    assert schedule.adaptations[0].startswith("nearest measured shape")
    assert schedule.builder_config is not None
    assert 4096 % int(schedule.builder_config["operand_k_tile"]) == 0
    assert 4096 >= int(schedule.builder_config["output_n_tile"])


def test_nothing_legal_is_declined():
    # K = 32 divides neither operand K tile.
    assert select_gemm_schedule("mm", "float16", 4096, 4096, 32) is None
    assert select_gemm_schedule("mm", "float32", 4096, 4096, 4096) is None
    # N = 65 leaves the output rows unaligned for TMA.
    assert select_gemm_schedule("addmm", "bfloat16", 96, 65, 1024) is None


@pytest.mark.parametrize("operation", ["mm", "addmm", "bmm"])
def test_specialization_builds_the_table_schedule(operation, monkeypatch):
    import torch
    from ayla.ptx_runtime import PtxLauncher

    [(batch, m, n, k)] = list(SCHEDULES[operation, "bfloat16"])[:1]
    lead = (batch,) if operation == "bmm" else ()
    shapes = [(*lead, m, k), (*lead, n, k), (*lead, m, n)]
    if operation == "addmm":
        shapes.insert(0, (n,))
    compiler = gemm_jit_compiler(operation, "bfloat16")
    monkeypatch.setattr(
        compiler,
        "_metadata",
        lambda _: (
            torch.device("cuda:0"),
            tuple(
                (
                    tuple(shape),
                    tuple(reversed(range(1, len(shape) + 1))),
                    torch.bfloat16,
                )
                for shape in shapes
            ),
        ),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    from contextlib import nullcontext

    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(
        PtxLauncher, "resources",
        lambda _: dict(local_bytes_per_thread=0, resident_ctas_on_device=132, grid_ctas=132),
    )
    launcher = compiler._launcher(())
    assert launcher.name == operation
    assert compiler.cache_size == 1


@pytest.mark.parametrize(
    ("wide_capacity", "pair_capacity", "expected_size"),
    [(3, 6, 4), (2, 6, 2), (2, 5, 4)],
)
def test_multicast_launcher_selects_by_resident_waves(
    monkeypatch, wide_capacity, pair_capacity, expected_size,
):
    from ayla import ptx_runtime

    def launcher(kernel):
        size = math.prod(kernel.cluster_dim)
        jobs = math.prod(kernel.grid_dim) // size
        capacity = {2: pair_capacity, 4: wide_capacity}[size]
        return SimpleNamespace(
            cluster_size=size,
            resources=lambda: dict(
                cluster_jobs=jobs, resident_clusters=capacity,
                grid_ctas=jobs * size, resident_ctas_on_device=capacity * size,
                local_bytes_per_thread=0,
            ),
        )

    monkeypatch.setattr(ptx_runtime, "make_ptx_launcher", launcher)
    config = dict(
        output_m_tile=64, output_n_tile=64, cluster_n_ctas=4,
        ptx_optimization_level=None, operand_move_attrs={"lhs": {"multicast": True}},
    )
    seed = GemmScheduleSeed(
        dict(config, multicast=True), config, (), None, None,
    )
    compiled = prepare_gemm_launcher("mm", "bfloat16", 1, 192, 256, 448, seed)
    assert compiled.cluster_size == expected_size


def test_addmm_transpose_uses_existing_column_major_view():
    module = _module("addmm", "bfloat16", 1, 256, 512, 128, True)
    [mm] = find_ops_of_type(module, MatmulOp)
    assert list(mm.lhs.type.sizes) == [512, 128]
    assert list(mm.dst.type.sizes) == [512, 256]
    assert list(mm.dst.type.strides) == [1, 512]
    assert list(mm.init.type.strides) == [1, 0]


def test_addmm_transpose_can_transfer_when_geometry_is_legal():
    incumbent = select_gemm_schedule("addmm", "bfloat16", 16384, 4096, 1024)
    cfg = {**_DEFAULTS, **incumbent.captured_config, "transpose_output": True}
    assert (
        _seed(cfg, "addmm", 16384, 4096, 1024, (1, 16384, 4096, 1024), exact=False)
        is not None
    )
