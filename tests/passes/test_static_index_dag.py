from ayla.base.ir import Value
from ayla.gpu_dialect import IndexAddOp, IndexType
from ayla.passes.verify_gpu_dialect import _static_index


def test_shared_index_dag_with_changing_cta_coordinates():
    coordinate = Value(name="coordinate", type=IndexType())
    expression = coordinate
    for _ in range(28):
        expression = IndexAddOp.build(expression, expression).results[0]

    # A shared DAG has 28 operations, despite 2**28 paths to its leaf.
    # Independent CTA environments must not reuse the preceding result.
    for cta in (0, 1, 3, 7):
        assert _static_index(expression, {coordinate: cta}) == cta * 2**28


def test_unknown_index_dag_does_not_poison_a_later_environment():
    coordinate = Value(name="coordinate", type=IndexType())
    expression = IndexAddOp.build(coordinate, coordinate).results[0]

    assert _static_index(expression, {}) is None
    assert _static_index(expression, {coordinate: 5}) == 10
