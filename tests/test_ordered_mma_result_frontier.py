"""A final engine completion publishes data, never another event's phase."""
import pytest

from ayla.analysis.sync import BarrierScope, SyncAnalysis
from ayla.base.ir import find_ops_of_type
from ayla.gpu_dialect import AllocOp, AsyncOp, AwaitOp, LockType, MoveOp, TmemTensorType
from tests.test_blackwell_pipeline import _module, MMA0, MMA1, READ


def pipeline(*, first_issuer=0, group=1, first_group=None):
    module = _module(f'{MMA0}\nawait(%l0: lock<tcgen05>) attrs={{waiter_warps: [0]}}\n'
                     f'{MMA1}\nawait(%l1: lock<tcgen05>) attrs={{waiter_warps: [0]}}\n{READ}\n{READ}')
    kernel = module.body.ops[0]
    first, last = find_ops_of_type(module, AsyncOp)
    for batch, batch_group in ((first, first_group or group), (last, group)):
        batch.lock.type.attrs['cta_group'] = batch_group
    first.body.ops[0].attrs['issuer_warp'] = first_issuer
    if group == 2:
        kernel.attrs['cluster_dim'] = [2, 1, 1]
        for value in kernel.body.arguments:
            if isinstance(value.type, TmemTensorType):
                value.type.attrs['cta_group'] = 2
    ready = AllocOp.build_with_fresh_id(
        LockType.build('tcgen05', {'cta_group': group, 'completion_role': 'result'}))
    kernel.body.ops.insert(0, ready)
    last.operands.append(ready.result())
    read = find_ops_of_type(module, MoveOp)[0]
    wait = AwaitOp.build(ready.result())
    kernel.body.ops.insert(kernel.body.ops.index(read), wait)
    return module, first, last, wait, find_ops_of_type(module, MoveOp)


@pytest.mark.parametrize('group', [1, 2])
def test_result_completion_publishes_older_writes_without_schedule_attribute(group):
    module, first, last, result, reads = pipeline(group=group)
    assert 'ordered_mma_completion' not in module.body.ops[0].attrs
    analysis = SyncAnalysis()
    analysis.analyze(module)
    assert all(analysis.targets[read].scope == BarrierScope.THREAD for read in reads)
    before = analysis.live_in(result)
    assert any(result.lock in e.completed_by
               for e in before.concurrent_memory_effects[last.body.ops[0].dst]
               if e.lock is first.lock and e.kind == 'W')


@pytest.mark.parametrize('change', ['issuer', 'group'])
def test_result_completion_does_not_cover_another_issue_stream(change):
    module, first, last, result, reads = pipeline(
        first_issuer=1 if change == 'issuer' else 0,
        first_group=2 if change == 'group' else 1)
    analysis = SyncAnalysis()
    analysis.analyze(module)
    assert analysis.targets[reads[0]].scope != BarrierScope.THREAD


def test_result_completion_does_not_retire_an_older_event_observation():
    module, first, last, result, reads = pipeline(group=2)
    analysis = SyncAnalysis()
    analysis.analyze(module)
    state = analysis.live_out(result)
    assert any(e.observed_lock is first.lock for e in state.concurrent_memory_effects[first.lock])
    assert all(result.lock not in e.completed_by
               for e in state.concurrent_memory_effects[first.lock])
    # Result readiness covers accumulator writes, not the input bank's
    # storage/reuse protocol, even when the same engine read that bank.
    assert all(result.lock not in e.completed_by
               for e in state.concurrent_memory_effects[first.body.ops[0].lhs])
