from types import SimpleNamespace

import pytest

from ayla.gemm_collection.multicast_schedule import narrower_multicast_schedule
from ayla.gemm_schedule_waves import choose_multicast_launcher


def _launcher(jobs, capacity, local=0):
    return SimpleNamespace(resources=lambda: dict(
        cluster_jobs=jobs, resident_clusters=capacity, local_bytes_per_thread=local
    ))


@pytest.mark.parametrize(
    "wide_jobs, pair_jobs, pair_capacity, pair_local, uses_pair",
    [(33, 66, 74, 0, False), (34, 68, 74, 0, True),
     (34, 80, 74, 0, False), (34, 68, 74, 4, False),
     (34, 68, 0, 0, False)],
)
def test_select_by_whole_cluster_waves(wide_jobs, pair_jobs, pair_capacity,
                                       pair_local, uses_pair):
    wide = _launcher(wide_jobs, 33)
    pair = _launcher(pair_jobs, pair_capacity, pair_local)
    builds = []

    def build():
        builds.append(pair)
        return pair

    assert choose_multicast_launcher(wide, build) is (pair if uses_pair else wide)
    assert bool(builds) == (wide_jobs > 33)


def test_blackwell_narrowing_preserves_native_pair_and_resets_physical_shape():
    wide = dict(cta_group=2, cluster_n_ctas=2, cluster_dim=[4, 1, 1])
    assert narrower_multicast_schedule(wide) == dict(
        cta_group=2, cluster_m_ctas=2, cluster_n_ctas=1, cluster_dim=None,
        output_grid_pocket=(1, 2),
    )
    assert wide["cluster_dim"] == [4, 1, 1]
    assert narrower_multicast_schedule(dict(wide, output_grid_size=132)) is None
    assert narrower_multicast_schedule(dict(wide, multicast_operands=False)) is None
    assert "output_grid_pocket" not in narrower_multicast_schedule(dict(wide, cluster_dim=[2, 2, 1]))
    assert narrower_multicast_schedule(dict(wide, output_grid_pocket=(2, 4)))["output_grid_pocket"] == (2, 4)


def test_blackwell_router_selects_one_wave_and_replays_changed_inputs():
    import torch
    from ayla.gemm_collection.blackwell_router import make_blackwell_router_launcher
    from tests.testing_utils import check_gemm

    if (not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0)
            or torch.cuda.get_device_properties(0).multi_processor_count != 148):
        pytest.skip("requires the qualified B200 cluster-wave boundary")
    launch = make_blackwell_router_launcher(
        m=512, n=3072, k=768, dtype="bf16", configuration=dict(
            allow_partial_tiles=True, cluster_dim=[8, 1, 1], cluster_n_ctas=4,
            cta_group=2, hoist_mma_descriptors=True, operand_stages=8,
            output_n_tile=96, output_store="stmatrix", pipeline={"mma_pending": 1},
            tmem_writeback_register_budget=64,
        ),
    )
    assert launch.partial_kernel.cluster_dim == (2, 1, 1)
    resources = launch.partial_launch.resources()
    assert resources["local_bytes_per_thread"] == 0
    assert resources["cluster_jobs"] <= resources["resident_clusters"]
    check_gemm(launch, 512, 3072, 768, "bf16", graph=True, runs=3, atol=1, rms=.002)
