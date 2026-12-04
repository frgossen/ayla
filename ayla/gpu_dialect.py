"""Concrete IR ops and types for the Ayla dialect."""

from __future__ import annotations

import enum
import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import total_ordering
from typing import ClassVar, Iterator, Literal, cast

from .base.ir import Block, Dialect, Op, Type, Value, find_ancestor, find_ancestor_of_type, find_ops_of_type
from .base.printer import Printer


class GpuDialect(Dialect):
    def __init__(self) -> None:
        super().__init__("gpu")

    def parse_module(self, source: str) -> ModuleOp:
        module = self.parse(source)
        assert isinstance(module, ModuleOp)
        return module


gpu_dialect = GpuDialect()


class GpuOp(Op):
    """Base for GPU operations with no operation-defined attributes."""

    @property
    def extra_attrs(self) -> dict[str, object]:
        return dict(self.attrs)


@gpu_dialect.register_op("module")
class ModuleOp(GpuOp):
    _DEFAULT_ATTRS = {
        "version": "9.0",
        "target": "sm_90a",
        "address_size": 64,
    }

    @classmethod
    def build(
        cls,
        body: Block,
        attrs: dict[str, object] | None = None,
    ) -> "ModuleOp":
        merged = {**cls._DEFAULT_ATTRS, **(attrs or {})}
        return cls(
            operands=[],
            results=[],
            attrs=merged,
            blocks=[body],
        )

    @property
    def body(self) -> Block:
        return self.blocks[0]

    @property
    def version(self) -> str:
        value = self.attrs["version"]
        assert isinstance(value, str)
        return value

    @property
    def target(self) -> str:
        value = self.attrs["target"]
        assert isinstance(value, str)
        return value

    @property
    def address_size(self) -> int:
        value = self.attrs["address_size"]
        assert isinstance(value, int)
        return value

    @property
    def extra_attrs(self) -> dict[str, object]:
        return {
            key: value
            for key, value in self.attrs.items()
            if key not in self._DEFAULT_ATTRS
        }

    def print(self, p: Printer) -> None:
        p.write("module")
        non_default = {
            k: v for k, v in self.attrs.items() if self._DEFAULT_ATTRS.get(k) != v
        }
        p.write_extra_attrs(non_default)
        p.write(" ")
        self.body.print(p, skip_label=True)

    @classmethod
    def parse_infix(cls, results, prefix: str, p):  # type: ignore[override]
        if prefix != cls.OP_ID:
            raise ValueError(
                f"expected op {cls.OP_ID!r}, got {prefix!r} at pos {p.pos}"
            )
        attrs = p.read_extra_attrs()
        brace = p.read_literal("{")
        body = Block.parse(brace, p, arguments=[])
        return cls.build(body, attrs=attrs)


@gpu_dialect.register_op("kernel")
class KernelOp(GpuOp):
    @classmethod
    def build(
        cls,
        name: str,
        body: Block,
        grid_dim: tuple[int | None, int | None, int | None] = (None, None, None),
        block_dim: tuple[int | None, int | None, int | None] = (None, None, None),
        cluster_dim: tuple[int | None, int | None, int | None] = (None, None, None),
        num_warp_groups: int | None = None,
        ptx_optimization_level: int | None = None,
        attrs: dict[str, object] | None = None,
    ) -> "KernelOp":
        attrs = dict(attrs or {})
        if "ptx_optimization_level" in attrs:
            raise ValueError("pass ptx_optimization_level as an explicit argument")
        if ptx_optimization_level is not None and ptx_optimization_level not in range(
            5
        ):
            raise ValueError("ptx_optimization_level must be in [0, 4]")
        if ptx_optimization_level is not None:
            attrs["ptx_optimization_level"] = ptx_optimization_level
        return cls(
            operands=[],
            results=[],
            attrs={
                "name": name,
                "grid_dim": list(grid_dim),
                "block_dim": list(block_dim),
                "cluster_dim": list(cluster_dim),
                "num_warp_groups": num_warp_groups,
                **attrs,
            },
            blocks=[body],
        )

    @property
    def name(self) -> str:
        return self.attrs["name"]  # type: ignore[return-value]

    @property
    def grid_dim(self) -> tuple[int | None, int | None, int | None]:
        return tuple(self.attrs["grid_dim"])  # type: ignore[return-value]

    @grid_dim.setter
    def grid_dim(self, value: Sequence[int | None]) -> None:
        self._set_launch_dim("grid_dim", value)

    @property
    def block_dim(self) -> tuple[int | None, int | None, int | None]:
        return tuple(self.attrs["block_dim"])  # type: ignore[return-value]

    @block_dim.setter
    def block_dim(self, value: Sequence[int | None]) -> None:
        self._set_launch_dim("block_dim", value)

    def _set_launch_dim(self, name: str, value: Sequence[int | None]) -> None:
        """Fill unknown axes while preserving bounds used by folding."""
        dims = list(value)
        if len(dims) != 3:
            raise ValueError(f"{name} must have three axes, got {dims}")
        current = cast(Sequence[int | None], self.attrs[name])
        for axis, (old, new) in enumerate(zip(current, dims, strict=True)):
            if old is not None and new != old:
                raise ValueError(f"{name}[{axis}] cannot change from {old} to {new}")
        self.attrs[name] = dims

    @property
    def cluster_dim(self) -> tuple[int | None, int | None, int | None]:
        return tuple(self.attrs["cluster_dim"])  # type: ignore[return-value]

    @property
    def num_warp_groups(self) -> int | None:
        return self.attrs["num_warp_groups"]  # type: ignore[return-value]

    @num_warp_groups.setter
    def num_warp_groups(self, value: int | None) -> None:
        self.attrs["num_warp_groups"] = value

    @property
    def ptx_optimization_level(self) -> int | None:
        return self.attrs.get("ptx_optimization_level")  # type: ignore[return-value]

    @property
    def num_threads(self) -> int | None:
        """Number of threads, or ``None`` if a block axis is unresolved."""
        if any(dim is None for dim in self.block_dim):
            return None
        return math.prod(self.block_dim)  # type: ignore[arg-type]

    @property
    def resolved_num_warp_groups(self) -> int | None:
        """Physical warpgroup count, unknown for incomplete/conflicting topology."""
        threads = self.num_threads
        if threads is None:
            return None
        groups, remainder = divmod(threads, HW_LEVEL_IDS[CollectiveLevel.WG].threads_per_id)
        if remainder:
            return None
        if self.num_warp_groups is not None and self.num_warp_groups != groups:
            return None
        return groups

    @property
    def is_clustered(self) -> bool:
        """Whether the launch has more than one CTA per cluster."""
        return math.prod(dim if dim is not None else 1 for dim in self.cluster_dim) > 1

    @property
    def has_repeated_tmem_allocation(self) -> bool:
        """Whether an enclosing loop can execute a TMEM allocation again."""
        return any(
            isinstance(alloc.result().type, TmemTensorType)
            and find_ancestor(alloc, lambda parent: isinstance(parent, ForOp)
                              and parent.trip_count > 1) is not None
            for alloc in find_ops_of_type(self, AllocOp)
        )

    @property
    def extra_attrs(self) -> dict[str, object]:
        return {
            k: v
            for k, v in self.attrs.items()
            if k
            not in (
                "name",
                "grid_dim",
                "block_dim",
                "cluster_dim",
                "num_warp_groups",
                "ptx_optimization_level",
            )
        }

    @property
    def signature(self) -> list[Type]:
        return [arg.type for arg in self.body.arguments]

    @property
    def body(self) -> Block:
        return self.blocks[0]

    def print(self, p: Printer) -> None:
        entry = self.body
        p.write(f"kernel @{self.name}(")
        for i, v in enumerate(entry.arguments):
            if i:
                p.write(", ")
            v.print(p)
        p.write(")")
        if any(d is not None for d in self.grid_dim):
            p.write(" grid_dim=")
            p.write_list_attr(list(self.grid_dim))
        if any(d is not None for d in self.block_dim):
            p.write(" block_dim=")
            p.write_list_attr(list(self.block_dim))
        if any(d is not None for d in self.cluster_dim):
            p.write(" cluster_dim=")
            p.write_list_attr(list(self.cluster_dim))
        if self.num_warp_groups is not None:
            p.write(f" num_warp_groups={self.num_warp_groups}")
        p.write_extra_attrs(
            self.attrs,
            skip_keys={
                "name",
                "grid_dim",
                "block_dim",
                "cluster_dim",
                "num_warp_groups",
            },
        )
        p.write(" ")
        self.body.print(p, skip_label=True)

    @classmethod
    def parse_infix(cls, results, prefix: str, p):  # type: ignore[override]
        if prefix != cls.OP_ID:
            raise ValueError(
                f"expected op {cls.OP_ID!r}, got {prefix!r} at pos {p.pos}"
            )
        p.read_literal("@")
        name = p.read_identifier()
        p.read_literal("(")
        args: list[Value] = []
        if not p.can_read_literal(")"):
            args.append(Value.parse(p))
            while p.can_read_literal(","):
                p.read_literal(",")
                args.append(Value.parse(p))
        p.read_literal(")")
        grid_dim = (None, None, None)
        block_dim = (None, None, None)
        cluster_dim = (None, None, None)
        if p.can_read_literal("grid_dim"):
            p.read_literal("grid_dim")
            p.read_literal("=")
            grid_dim = tuple(p.read_list_attr())
        if p.can_read_literal("block_dim"):
            p.read_literal("block_dim")
            p.read_literal("=")
            block_dim = tuple(p.read_list_attr())
        if p.can_read_literal("cluster_dim"):
            p.read_literal("cluster_dim")
            p.read_literal("=")
            cluster_dim = tuple(p.read_list_attr())
        num_warp_groups = None
        if p.can_read_literal("num_warp_groups"):
            p.read_literal("num_warp_groups")
            p.read_literal("=")
            num_warp_groups = p.read_int()
        attrs = p.read_extra_attrs()
        brace = p.read_literal("{")
        body = Block.parse(brace, p, arguments=args)
        ptx_optimization_level = attrs.pop("ptx_optimization_level", None)
        assert ptx_optimization_level is None or isinstance(
            ptx_optimization_level,
            int,
        )
        return cls.build(
            name,
            body,
            grid_dim=grid_dim,
            block_dim=block_dim,
            cluster_dim=cluster_dim,
            num_warp_groups=num_warp_groups,
            ptx_optimization_level=ptx_optimization_level,
            attrs=attrs,
        )


@total_ordering
class CollectiveLevel(enum.Enum):
    """A hardware hierarchy level and its granularity within that level."""

    THREAD = (0, 1)
    THREAD_32 = (0, 32)
    WG = (1, 1)
    BLOCK = (2, 1)
    CLUSTER = (3, 1)
    GRID = (4, 1)

    def __init__(self, hierarchy: int, granularity: int) -> None:
        self.hierarchy = hierarchy
        self.granularity = granularity

    def __lt__(self, other: CollectiveLevel) -> bool:
        if not isinstance(other, CollectiveLevel):
            return NotImplemented
        return self.value < other.value

    @property
    def syntax(self) -> str:
        if self.hierarchy == CollectiveLevel.THREAD.hierarchy:
            return "thread" if self.granularity == 1 else f"{self.granularity}t"
        return self.name.lower()

    @classmethod
    def from_syntax(cls, syntax: str) -> CollectiveLevel:
        if syntax.endswith("t") and syntax[:-1].isdigit():
            granularity = int(syntax[:-1])
            levels = [
                level
                for level in cls
                if level.hierarchy == cls.THREAD.hierarchy
                and level.granularity == granularity
            ]
            if len(levels) == 1:
                return levels[0]
        try:
            return cls[syntax.upper()]
        except KeyError as error:
            raise ValueError(f"unknown collective level {syntax!r}") from error

    # TODO: Replace uses of join with max; collective levels form a total
    # order, and max may be easier to read.
    def join(self, other: CollectiveLevel) -> CollectiveLevel:
        return max(self, other)


class CollectiveAxis(enum.IntEnum):
    X = 0
    Y = 1
    Z = 2


def join_collectives(
    lhs: dict[CollectiveAxis, CollectiveLevel],
    rhs: dict[CollectiveAxis, CollectiveLevel],
) -> dict[CollectiveAxis, CollectiveLevel]:
    """The per-axis join of two collectives."""
    return {axis: lhs[axis].join(rhs[axis]) for axis in CollectiveAxis}


def is_grid_collective(
    collective: dict[CollectiveAxis, CollectiveLevel],
    axes: tuple[CollectiveAxis, ...] = tuple(CollectiveAxis),
) -> bool:
    return all(collective[axis] >= CollectiveLevel.GRID for axis in axes)


def _print_collective(
    p: Printer,
    collective: dict[CollectiveAxis, CollectiveLevel],
) -> None:
    levels: dict[CollectiveLevel, str] = {}
    for axis in CollectiveAxis:
        dim = axis.name.lower()
        level = collective[axis]
        levels[level] = levels.get(level, "") + dim
    if levels == {CollectiveLevel.THREAD: "xyz"}:
        return
    p.write(" collective=")
    bracketed = len(levels) > 1
    if bracketed:
        p.write("[")
    for i, (level, dims) in enumerate(levels.items()):
        if i:
            p.write(", ")
        p.write(f"{dims}.{level.syntax}")
    if bracketed:
        p.write("]")


def _parse_collective(p) -> dict[CollectiveAxis, CollectiveLevel]:
    if not p.can_read_literal("collective"):
        return {axis: CollectiveLevel.THREAD for axis in CollectiveAxis}
    p.read_literal("collective")
    p.read_literal("=")
    bracketed = p.can_read_literal("[")
    if bracketed:
        p.read_literal("[")
    collective = {}
    while True:
        dims = p.read_identifier()
        p.read_literal(".")
        level = p.read_identifier(allow_leading_digits=True)
        for dim in dims:
            collective[CollectiveAxis[dim.upper()]] = CollectiveLevel.from_syntax(level)
        if not bracketed or not p.can_read_literal(","):
            break
        p.read_literal(",")
    if bracketed:
        p.read_literal("]")
    return collective


@gpu_dialect.register_op("matmul")
class MatmulOp(GpuOp):
    @classmethod
    def build(
        cls,
        lhs: Value,
        rhs: Value,
        dst: Value,
        collective: dict[CollectiveAxis, CollectiveLevel],
        attrs: dict[str, object] | None = None,
        init: Value | None = None,
    ) -> "MatmulOp":
        a: dict[str, object] = dict(attrs or {})
        if "collective" in a:
            raise ValueError("pass collective as an explicit argument")
        a["collective"] = dict(collective)
        return cls(
            operands=[lhs, rhs, dst, *([init] if init is not None else [])],
            results=[],
            attrs=a,
        )

    @property
    def lhs(self) -> Value:
        return self.operands[0]

    @property
    def rhs(self) -> Value:
        return self.operands[1]

    @property
    def dst(self) -> Value:
        return self.operands[2]

    @property
    def init(self) -> Value | None:
        """Accumulator initializer: a rank-0 scalar or a destination-shaped
        tensor. Without one, the matmul accumulates into ``dst``.

        TODO: Drop the initializer so a matmul always accumulates. A scalar
        becomes an ``elementwise fill`` of ``dst`` ahead of the matmul and a
        tensor a ``move`` into it; PromoteBuffers carries that prologue onto
        the promoted accumulator, as it already does the epilogue.
        """
        return self.operands[3] if len(self.operands) == 4 else None

    @property
    def accumulate(self) -> bool:
        """Whether the matmul adds into ``dst``; ``accumulate: false`` overwrites
        it with ``lhs @ rhs``, WGMMA's ``scale-d``."""
        return cast(bool, self.attrs.get("accumulate", True))

    @property
    def collective(self) -> dict[CollectiveAxis, CollectiveLevel]:
        return self.attrs["collective"]  # type: ignore[return-value]

    def collective_level(self, axis: CollectiveAxis) -> CollectiveLevel:
        return self.collective[axis]

    def narrow_collective_level(
        self,
        axis: CollectiveAxis,
        level: CollectiveLevel,
    ) -> None:
        current = self.collective_level(axis)
        assert level.join(current) == current
        self.collective[axis] = level

    @property
    def extra_attrs(self) -> dict[str, object]:
        return {k: v for k, v in self.attrs.items() if k != "collective"}

    def print(self, p: Printer) -> None:
        p.write("matmul(")
        for i, operand in enumerate(self.operands):
            if i:
                p.write(", ")
            operand.print(p)
        p.write(")")
        _print_collective(p, self.collective)
        p.write_extra_attrs(self.attrs, skip_keys=("collective",))

    @classmethod
    def parse_infix(cls, results, prefix: str, p):  # type: ignore[override]
        if prefix != cls.OP_ID:
            raise ValueError(
                f"expected op {cls.OP_ID!r}, got {prefix!r} at pos {p.pos}"
            )
        assert not results
        p.read_literal("(")
        operands = [Value.parse(p)]
        for _ in range(2):
            p.read_literal(",")
            operands.append(Value.parse(p))
        if p.can_read_literal(","):
            p.read_literal(",")
            operands.append(Value.parse(p))
        p.read_literal(")")
        collective = _parse_collective(p)
        attrs = p.read_extra_attrs()
        return cls.build(
            *operands[:3],
            collective=collective,
            attrs=attrs,
            init=operands[3] if len(operands) == 4 else None,
        )


@gpu_dialect.register_op("tile")
class TileOp(GpuOp):
    """Select a sub-region (view) of a buffer.

    Each index advances the view origin by the corresponding result size.

    ``maybe_partial`` marks a tile whose logical extent may cross the valid
    bounds of its source for some index values. Consumers must then provide
    defined out-of-bounds behavior.

    ``native_tmem_view`` explicitly selects a native M64/M128 accumulator
    layout in a column region of a physical 128-row TMEM arena. It changes
    row ownership rather than cropping the parent's logical rows.
    """

    @classmethod
    def build(
        cls,
        arg: Value,
        indices: list[Value | int],
        type: Type,
        attrs: dict[str, object] | None = None,
        maybe_partial: bool = False,
    ) -> "TileOp":
        operands: list[Value] = [arg]
        static_indices: list[int | None] = []
        for idx in indices:
            if isinstance(idx, int):
                static_indices.append(idx)
            else:
                static_indices.append(None)
                operands.append(idx)
        result = Value(name=None, type=type)
        attrs = dict(attrs or {})
        if maybe_partial:
            attrs["maybe_partial"] = True
        return cls(
            operands=operands,
            results=[result],
            attrs={"static_indices": static_indices, **attrs},
        )

    @property
    def arg(self) -> Value:
        return self.operands[0]

    @property
    def static_indices(self) -> list[int | None]:
        assert "static_indices" in self.attrs, (
            "TileOp: missing required `static_indices` attr"
        )
        return self.attrs["static_indices"]  # type: ignore[return-value]

    @property
    def indices(self) -> list[Value | int]:
        dyn = iter(self.operands[1:])
        return [s if s is not None else next(dyn) for s in self.static_indices]

    @property
    def maybe_partial(self) -> bool:
        return bool(self.attrs.get("maybe_partial", False))

    @property
    def extra_attrs(self) -> dict[str, object]:
        return {
            key: value
            for key, value in self.attrs.items()
            if key not in ("static_indices", "maybe_partial")
        }

    def print(self, p: Printer) -> None:
        for i, v in enumerate(self.results):
            if i:
                p.write(", ")
            v.print(p)
        p.write(f" = {self.op_id}(")
        self.arg.print(p)
        for idx in self.indices:
            p.write(", ")
            if isinstance(idx, int):
                p.write_literal_attr(idx)
            else:
                idx.print(p)
        p.write(")")
        p.write_extra_attrs(self.attrs, skip_keys=("static_indices",))

    @classmethod
    def parse_infix(cls, results: list[Value], prefix: str, p):  # type: ignore[override]
        if prefix != cls.OP_ID:
            raise ValueError(
                f"expected op {cls.OP_ID!r}, got {prefix!r} at pos {p.pos}"
            )
        p.read_literal("(")
        arg = Value.parse(p)
        operands: list[Value] = [arg]
        static_indices: list[int | None] = []
        while p.can_read_literal(","):
            p.read_literal(",")
            if p.is_at("%"):
                static_indices.append(None)
                operands.append(Value.parse(p))
            else:
                lit = p.read_literal_attr()
                if not isinstance(lit, int):
                    raise ValueError(f"TileOp: static index must be int, got {lit!r}")
                static_indices.append(lit)
        p.read_literal(")")
        attrs = p.read_extra_attrs()
        return cls(
            operands=operands,
            results=results,
            attrs={"static_indices": static_indices, **attrs},
        )


@gpu_dialect.register_op("reshape")
class ReshapeOp(GpuOp):
    """Reinterpret a dense tensor with a different shape without moving data."""

    @classmethod
    def build(cls, arg: Value, type: Type) -> "ReshapeOp":
        return cls(
            operands=[arg],
            results=[Value(name=None, type=type)],
        )

    @property
    def arg(self) -> Value:
        return self.operands[0]


@gpu_dialect.register_op("reduce")
class ReduceOp(GpuOp):
    """Accumulate a reduction into a destination.

    The final source dimension is always the reduction dimension. Source and
    destination have the same rank, and all preceding dimensions are matching
    parallel dimensions.

    The ``collective`` attribute describes the collective level at which the
    reduction is executed. Output ownership remains encoded by the destination
    type, for example ``wrmem``.

    Equal source and destination shapes represent a partial-reduction step;
    a smaller destination combines those partials.
    """

    NEUTRAL_ELEMENTS: ClassVar[dict[str, float | int | None]] = {
        "max": float("-inf"),
        "sum": 0.0,
    }

    @classmethod
    def build(
        cls,
        dst: Value,
        src: Value,
        fn: str,
        collective: dict[CollectiveAxis, CollectiveLevel],
        attrs: dict[str, object] | None = None,
        init: float | int | None = None,
    ) -> "ReduceOp":
        a: dict[str, object] = dict(attrs or {})
        if "fn" in a:
            raise ValueError("pass fn as an explicit argument")
        if "collective" in a:
            raise ValueError("pass collective as an explicit argument")
        if "init" in a:
            raise ValueError("pass init as an explicit argument")
        a["fn"] = fn
        a["collective"] = dict(collective)
        if init is not None:
            a["init"] = init
        return cls(
            operands=[dst, src],
            results=[],
            attrs=a,
        )

    @property
    def dst(self) -> Value:
        return self.operands[0]

    @property
    def src(self) -> Value:
        return self.operands[1]

    @property
    def fn(self) -> str:
        return self.attrs["fn"]  # type: ignore[return-value]

    @property
    def init(self) -> float | int | None:
        return self.attrs.get("init")  # type: ignore[return-value]

    @property
    def collective(self) -> dict[CollectiveAxis, CollectiveLevel]:
        return self.attrs["collective"]  # type: ignore[return-value]

    @property
    def extra_attrs(self) -> dict[str, object]:
        return {
            key: value
            for key, value in self.attrs.items()
            if key not in ("collective", "fn", "init")
        }

    def print(self, p: Printer) -> None:
        p.write(f"{self.op_id} {self.fn}(")
        for index, operand in enumerate(self.operands):
            if index:
                p.write(", ")
            operand.print(p)
        p.write(")")
        _print_collective(p, self.collective)
        p.write_extra_attrs(self.attrs, skip_keys=("collective", "fn"))

    @classmethod
    def parse_infix(
        cls,
        results: list[Value],
        prefix: str,
        p,
    ) -> "ReduceOp":  # type: ignore[override]
        if prefix != cls.OP_ID:
            raise ValueError(
                f"expected op {cls.OP_ID!r}, got {prefix!r} at pos {p.pos}"
            )
        fn = p.read_identifier()
        p.read_literal("(")
        operands: list[Value] = []
        if not p.can_read_literal(")"):
            operands.append(Value.parse(p))
            while p.can_read_literal(","):
                p.read_literal(",")
                operands.append(Value.parse(p))
        p.read_literal(")")
        collective = _parse_collective(p)
        attrs = p.read_extra_attrs()
        if "fn" in attrs:
            raise ValueError("reduce function must not also appear in attrs")
        if "collective" in attrs:
            raise ValueError("reduce collective must not also appear in attrs")
        return cls(
            operands=operands,
            results=results,
            attrs={"fn": fn, "collective": collective, **attrs},
        )


@gpu_dialect.register_op("elementwise")
class ElementwiseOp(GpuOp):
    """One scalar function over corresponding elements of its sources.

    ``fn`` names the function and is part of the op's textual syntax. Exp,
    tanh, relu and the rest still share one operation because they differ only
    in the instructions they lower to.

    The first operand is the destination and the rest are sources. Passing the
    same value as the destination and first source computes in place.

    Lowering minimizes temporary register live ranges by default; ``ilp``
    asks for one wide schedule with more instruction-level parallelism
    instead. A source is only overwritten when it is also the destination;
    the backend remains responsible for register reuse between distinct values.

    ``fill`` broadcasts a rank-0 source into every destination element.

    TODO: generalize to several destinations.
    """

    ARITIES: ClassVar[dict[str, int]] = {
        "convert": 1,
        "fill": 1,
        "mul": 2,
        "add": 2,
        "sigmoid": 1,
        "silu": 1,
    }

    @classmethod
    def build(
        cls,
        dst: Value,
        srcs: list[Value],
        fn: str,
        attrs: dict[str, object] | None = None,
        *,
        ilp: bool = False,
    ) -> "ElementwiseOp":
        return cls(
            operands=[dst, *srcs],
            results=[],
            attrs={"fn": fn, **(attrs or {}), **({"ilp": True} if ilp else {})},
        )

    @property
    def dst(self) -> Value:
        return self.operands[0]

    def src(self, index: int) -> Value:
        return self.operands[index + 1]

    @property
    def num_srcs(self) -> int:
        return len(self.operands) - 1

    @property
    def fn(self) -> str:
        return self.attrs["fn"]  # type: ignore[return-value]

    @property
    def ilp(self) -> bool:
        """Whether lowering should prefer one wide schedule over few registers."""
        return self.attrs.get("ilp", False)  # type: ignore[return-value]

    @property
    def extra_attrs(self) -> dict[str, object]:
        return {key: value for key, value in self.attrs.items() if key != "fn"}

    def print(self, p: Printer) -> None:
        p.write(f"{self.op_id} {self.fn}(")
        for index, operand in enumerate(self.operands):
            if index:
                p.write(", ")
            operand.print(p)
        p.write(")")
        p.write_extra_attrs(self.attrs, skip_keys=("fn",))

    @classmethod
    def parse_infix(
        cls,
        results: list[Value],
        prefix: str,
        p,
    ) -> "ElementwiseOp":  # type: ignore[override]
        if prefix != cls.OP_ID:
            raise ValueError(
                f"expected op {cls.OP_ID!r}, got {prefix!r} at pos {p.pos}"
            )
        fn = p.read_identifier()
        p.read_literal("(")
        operands: list[Value] = []
        if not p.can_read_literal(")"):
            operands.append(Value.parse(p))
            while p.can_read_literal(","):
                p.read_literal(",")
                operands.append(Value.parse(p))
        p.read_literal(")")
        attrs = p.read_extra_attrs()
        if "fn" in attrs:
            raise ValueError("elementwise function must not also appear in attrs")
        return cls(
            operands=operands,
            results=results,
            attrs={"fn": fn, **attrs},
        )


@gpu_dialect.register_op("alloc")
class AllocOp(GpuOp):
    """Allocate a register, shared, or tensor-memory tensor.

    An allocation only provides storage; ``elementwise fill`` initializes it.

    The `id` attr names the buffer: two allocations are the same one only if
    they carry the same id, which is what lets CSE treat an allocation like any
    other value-identical op. Every allocation carries one.

    A pass that wants a buffer of its own calls `build_with_fresh_id`, which
    takes the next id from a counter shared by the process. `build` takes the id
    as an argument instead, for when it has to be a particular one.
    """

    _id_counter: ClassVar[Iterator[int]] = itertools.count()

    @classmethod
    def fresh_id(cls) -> int:
        return next(cls._id_counter)

    @classmethod
    def build(
        cls,
        type: Type,
        id: int,
        attrs: dict[str, object] | None = None,
    ) -> "AllocOp":
        a: dict[str, object] = dict(attrs or {})
        if "init" in a:
            raise ValueError("alloc does not initialize; use elementwise fill")
        a["id"] = id
        result = Value(name=None, type=type)
        return cls(operands=[], results=[result], attrs=a)

    @classmethod
    def build_with_fresh_id(
        cls,
        type: Type,
        attrs: dict[str, object] | None = None,
    ) -> "AllocOp":
        """Build an allocation that is nobody else's buffer."""
        return cls.build(type, id=cls.fresh_id(), attrs=attrs)

    @property
    def extra_attrs(self) -> dict[str, object]:
        return {key: value for key, value in self.attrs.items() if key != "id"}


@gpu_dialect.register_op("dealloc")
class DeallocOp(GpuOp):
    """Release an explicitly managed architecture-specific allocation."""

    @classmethod
    def build(cls, value: Value) -> "DeallocOp":
        assert isinstance(value.type, TmemTensorType) or (
            isinstance(value.type, LockType) and value.type.is_event
        ), (
            f"DeallocOp: expected tensor memory or a completion lock; got {value.type}"
        )
        return cls(operands=[value], results=[])

    @property
    def value(self) -> Value:
        return self.operands[0]


@gpu_dialect.register_op("reinterpret")
class ReinterpretOp(GpuOp):
    """Reinterpret a typed region at a byte offset into existing storage.

    The operation does not allocate, convert, or move data. Its result aliases
    ``arg`` and may describe part of it with a different tensor shape,
    dtype, or physical layout. Only shared-memory storage and result types are
    supported today.
    """

    @classmethod
    def build(
        cls,
        arg: Value,
        type: Type,
        byte_offset: int = 0,
    ) -> "ReinterpretOp":
        if not isinstance(arg.type, SmemTensorType):
            raise ValueError("reinterpret: arg must be shared memory")
        if not isinstance(type, SmemTensorType):
            raise ValueError("reinterpret: result must be shared memory")
        if not isinstance(byte_offset, int) or byte_offset < 0:
            raise ValueError("reinterpret: byte_offset must be non-negative")
        return cls(
            operands=[arg],
            results=[Value(name=None, type=type)],
            attrs={"byte_offset": byte_offset},
        )

    @property
    def arg(self) -> Value:
        return self.operands[0]

    @property
    def byte_offset(self) -> int:
        return self.attrs["byte_offset"]  # type: ignore[return-value]

    @property
    def extra_attrs(self) -> dict[str, object]:
        return {key: value for key, value in self.attrs.items() if key != "byte_offset"}


@gpu_dialect.register_op("move")
class MoveOp(GpuOp):
    """Move data into a destination, with optional indices and collectivity."""

    @classmethod
    def build(
        cls,
        dst: Value,
        src: Value,
        indices: list[Value] | None = None,
        *,
        collective: dict[CollectiveAxis, CollectiveLevel],
        multicast: bool = False,
        attrs: dict[str, object] | None = None,
    ) -> "MoveOp":
        operands = [dst, src] + (indices or [])
        attrs = dict(attrs or {})
        if "multicast" in attrs:
            raise ValueError("pass multicast as an explicit argument")
        attrs["collective"] = dict(collective)
        if multicast is not False:
            attrs["multicast"] = multicast
        return cls(
            operands=operands,
            results=[],
            attrs=attrs,
        )

    @property
    def dst(self) -> Value:
        return self.operands[0]

    @property
    def src(self) -> Value:
        return self.operands[1]

    @property
    def indices(self) -> list[Value]:  # TODO: Does MoveOp need indices?
        return self.operands[2:]

    @property
    def collective(self) -> dict[CollectiveAxis, CollectiveLevel]:
        return self.attrs["collective"]  # type: ignore[return-value]

    @property
    def multicast(self) -> bool:
        return self.attrs.get("multicast", False)  # type: ignore[return-value]

    @property
    def extra_attrs(self) -> dict[str, object]:
        return {
            key: value
            for key, value in self.attrs.items()
            if key not in ("collective", "multicast")
        }

    def print(self, p: Printer) -> None:
        p.write("move(")
        for i, operand in enumerate(self.operands):
            if i:
                p.write(", ")
            operand.print(p)
        p.write(")")
        _print_collective(p, self.collective)
        p.write_extra_attrs(self.attrs, skip_keys=("collective",))

    @classmethod
    def parse_infix(cls, results, prefix: str, p):  # type: ignore[override]
        if prefix != cls.OP_ID:
            raise ValueError(
                f"expected op {cls.OP_ID!r}, got {prefix!r} at pos {p.pos}"
            )
        assert not results
        p.read_literal("(")
        operands = [Value.parse(p)]
        while p.can_read_literal(","):
            p.read_literal(",")
            operands.append(Value.parse(p))
        p.read_literal(")")
        collective = _parse_collective(p)
        attrs = p.read_extra_attrs()
        multicast = attrs.pop("multicast", False)
        return cls.build(
            operands[0],
            operands[1],
            operands[2:],
            collective=collective,
            multicast=multicast,  # type: ignore[arg-type]
            attrs=attrs,
        )


@gpu_dialect.register_op("tma_move")
class TmaMoveOp(GpuOp):
    """Synchronous TMA bulk transfer with explicit collectivity.

    One operand is a TMA descriptor (gmem side), the other is smem. Indices are
    per-dim element coordinates for the TMA engine. Direction (load/store) is
    determined by which side is smem vs tma_desc. Completion tracking is the
    surrounding ``async { ... }`` wrapper's job (it owns the lock), so this op
    carries no lock itself — mirroring ``move`` and ``matmul``.
    """

    @classmethod
    def build(
        cls,
        dst: Value,
        src: Value,
        *,
        indices: list[Value],
        collective: dict[CollectiveAxis, CollectiveLevel],
        attrs: dict[str, object] | None = None,
        l2_cache_hint: str | None = None,
        multicast: bool = False,
    ) -> "TmaMoveOp":
        operands = [dst, src] + indices
        attrs = dict(attrs or {})
        if "multicast" in attrs:
            raise ValueError("pass multicast as an explicit argument")
        attrs["collective"] = dict(collective)
        if l2_cache_hint is not None:
            attrs["l2_cache_hint"] = l2_cache_hint
        if multicast is not False:
            attrs["multicast"] = multicast
        return cls(operands=operands, results=[], attrs=attrs)

    @property
    def dst(self) -> Value:
        return self.operands[0]

    @property
    def src(self) -> Value:
        return self.operands[1]

    @property
    def indices(self) -> list[Value]:
        return self.operands[2:]

    @property
    def l2_cache_hint(self) -> str | None:
        hint = self.attrs.get("l2_cache_hint")
        if hint not in (None, "evict_first", "evict_last"):
            raise ValueError(f"unsupported TMA L2 cache hint {hint!r}")
        return hint  # type: ignore[return-value]

    @property
    def multicast(self) -> bool:
        return self.attrs.get("multicast", False)  # type: ignore[return-value]

    @property
    def collective(self) -> dict[CollectiveAxis, CollectiveLevel]:
        return self.attrs["collective"]  # type: ignore[return-value]

    @property
    def extra_attrs(self) -> dict[str, object]:
        return {
            key: value
            for key, value in self.attrs.items()
            if key not in ("collective", "l2_cache_hint", "multicast")
        }

    def print(self, p: Printer) -> None:
        p.write("tma_move(")
        for i, operand in enumerate(self.operands):
            if i:
                p.write(", ")
            operand.print(p)
        p.write(")")
        _print_collective(p, self.collective)
        p.write_extra_attrs(self.attrs, skip_keys=("collective",))

    @classmethod
    def parse_infix(cls, results, prefix: str, p):  # type: ignore[override]
        if prefix != cls.OP_ID:
            raise ValueError(
                f"expected op {cls.OP_ID!r}, got {prefix!r} at pos {p.pos}"
            )
        assert not results
        p.read_literal("(")
        operands = [Value.parse(p)]
        while p.can_read_literal(","):
            p.read_literal(",")
            operands.append(Value.parse(p))
        p.read_literal(")")
        collective = _parse_collective(p)
        attrs = p.read_extra_attrs()
        l2_cache_hint = attrs.pop("l2_cache_hint", None)
        multicast = attrs.pop("multicast", False)
        return cls.build(
            operands[0],
            operands[1],
            indices=operands[2:],
            collective=collective,
            attrs=attrs,
            l2_cache_hint=l2_cache_hint,  # type: ignore[arg-type]
            multicast=multicast,  # type: ignore[arg-type]
        )


@gpu_dialect.register_type("lock")
class LockType(Type):
    """Shared synchronization handle for async operations.

    Allocated once, passed to multiple async ops that register work on it,
    then passed to ``await`` to drain all registered work.  Maps to an
    mbarrier (TMA) or the wgmma commit-group counter at the hardware level.

    The ``kind`` attribute encodes the hardware mechanism:
      - ``"mbar"``: mbarrier-based (lock value = mbarrier smem address).
        An ``arrivals`` type attribute declares a gather resource with one
        arrival per warp; it is consumed by BarrierOp, not AsyncOp/AwaitOp.
      - ``"cluster_mbar"``: cluster-to-leader rendezvous mbarrier in shared
        memory (lock value = the rank-0 CTA's mbarrier address)
      - ``"wgmma"``: wgmma commit-group counter (lock value unused)
      - ``"tcgen05"``: Blackwell MMA completion mbarrier (CTA-wide await)
      - ``"bulk"``: bulk async commit-group (TMA stores)
      - ``None``: unspecified (set by lower_to_async before PTX lowering)
    """

    @classmethod
    def build(
        cls, kind: str | None = None, attrs: dict[str, object] | None = None
    ) -> "LockType":
        return cls(attrs={"kind": kind, **(attrs or {})})

    @property
    def kind(self) -> str | None:
        kind = self.attrs.get("kind")
        assert kind is None or isinstance(kind, str)
        return kind

    @property
    def supports_partial_await(self) -> bool:
        """Whether an await may leave newer hardware groups pending."""
        return self.kind in ("wgmma", "bulk")

    @property
    def orders_async_writes(self) -> bool:
        """Whether consecutive MMA issues order their accumulator updates."""
        return self.kind in ("wgmma", "tcgen05")

    @property
    def is_event(self) -> bool:
        """Whether completion is a phase-tracked mbarrier event."""
        return self.kind in ("mbar", "tcgen05")

    @property
    def cta_group(self) -> int:
        return self.attrs.get("cta_group", 1)  # type: ignore[return-value]

    def print(self, p: Printer) -> None:
        p.write("lock<")
        p.write(self.kind if self.kind is not None else "?")
        p.write_extra_attrs(self.attrs, skip_keys=("kind",))
        p.write(">")

    @classmethod
    def parse(cls, prefix: str, p) -> "LockType":
        assert prefix == "lock"
        p.read_literal("<")
        if p.can_read_literal("?"):
            p.read_literal("?")
            kind = None
        else:
            kind = p.read_identifier()
        extra = p.read_extra_attrs()
        p.read_literal(">")
        return cls.build(kind=kind, attrs=extra)


@gpu_dialect.register_op("await")
class AwaitOp(GpuOp):
    """Wait for async work registered on a lock.

    By default this drains the lock. Queue-backed locks may use the generic
    ``pending`` attribute to retain that many newer hardware groups.

    Bulk locks default to source-read completion, permitting reuse of staging
    memory. Set ``bulk_read_only=False`` to also complete destination writes
    and make them visible to the executing thread. Other threads still need
    publication. A source-only drain does not complete destination writes.
    """

    @classmethod
    def build(cls, lock: Value, attrs: dict[str, object] | None = None) -> "AwaitOp":
        assert isinstance(lock.type, LockType), (
            f"AwaitOp: expected LockType; got {lock.type}"
        )
        return cls(operands=[lock], results=[], attrs=attrs or {})

    @property
    def lock(self) -> Value:
        return self.operands[0]

    @lock.setter
    def lock(self, value: Value) -> None:
        self.operands[0] = value

    @property
    def waiter_warps(self) -> tuple[int, ...] | None:
        """Warps observing completion; None preserves all-CTA participation.

        All actors advance their private event parity, including nonwaiters.
        Observing completion in one warp does not publish it to other warps.
        """
        value = self.attrs.get("waiter_warps")
        return None if value is None else tuple(value)

    @property
    def pending_groups(self) -> int:
        return cast(int, self.attrs.get("pending", 0))

    @property
    def bulk_read_only(self) -> bool:
        """Whether a bulk wait completes source reads only."""
        return cast(bool, self.attrs.get("bulk_read_only", True))

    @property
    def is_full_wait(self) -> bool:
        """Whether this wait leaves no newer hardware groups pending."""
        return self.pending_groups == 0


@gpu_dialect.register_op("barrier")
class BarrierOp(GpuOp):
    """A rendezvous / synchronization point across a set of threads.

    It only establishes a happens-before across its participating threads.
    Most hardware-backed scopes need no operand. A phase-tracked ``block_leader``
    barrier carries an ordinary mbarrier with its arrival count. A ``cluster_to_leader`` barrier
    carries its cluster mbarrier, while a software grid barrier carries its
    zero-initialized global-memory
    synchronization buffer. Kernels using a grid barrier must be scheduled so
    all participating blocks can be resident concurrently.

    The ``scope`` attribute records the participant set and direction, one of:
    ``thread``, ``warp``, ``warpgroup``, ``block_leader``, ``block``,
    ``cluster_to_leader``, ``leader_to_cluster``, ``cluster``, ``grid``.
    """

    @classmethod
    def build(
        cls,
        scope: str = "block",
        sync: Value | None = None,
        attrs: dict[str, object] | None = None,
    ) -> "BarrierOp":
        return cls(
            operands=[] if sync is None else [sync],
            results=[],
            attrs={"scope": scope, **(attrs or {})},
        )

    @property
    def scope(self) -> str:
        return self.attrs["scope"]  # type: ignore[return-value]

    @property
    def extra_attrs(self) -> dict[str, object]:
        return {key: value for key, value in self.attrs.items() if key != "scope"}

    # TODO: Replace explicit synchronization operands once their scratch
    # allocations have an owner.
    @property
    def sync(self) -> Value | None:
        return self.operands[0] if self.operands else None


@gpu_dialect.register_op("if")
class IfOp(GpuOp):
    """Execute a region when its predicate is true."""

    @classmethod
    def build(
        cls,
        condition: Value,
        body: Block,
    ) -> "IfOp":
        assert isinstance(condition.type, PredicateType), (
            f"IfOp: expected PredicateType; got {condition.type}"
        )
        return cls(
            operands=[condition],
            results=[],
            blocks=[body],
        )

    @property
    def condition(self) -> Value:
        return self.operands[0]

    @property
    def body(self) -> Block:
        return self.blocks[0]

    def print(self, p: Printer) -> None:
        p.write("if(")
        self.condition.print(p)
        p.write(") ")
        self.body.print(p, skip_label=True)

    @classmethod
    def parse_infix(cls, results, prefix: str, p):  # type: ignore[override]
        if prefix != cls.OP_ID:
            raise ValueError(
                f"expected op {cls.OP_ID!r}, got {prefix!r} at pos {p.pos}"
            )
        assert not results
        p.read_literal("(")
        condition = Value.parse(p)
        p.read_literal(")")
        brace = p.read_literal("{")
        body = Block.parse(brace, p, arguments=[])
        return cls.build(condition, body)


@gpu_dialect.register_op("async")
class AsyncOp(GpuOp):
    """A group of async work issued together with explicit completion events.

    Wraps a body block of ops that run asynchronously under one ``lock``. The
    completion locks are the operands — what an async op carries beyond the plain op(s)
    it wraps — while the work ops inside keep their own (matmul/move) operands.
    Completion is observed by ``await(%lock)``. Additional tcgen05 events
    signal the same data work while retaining independent phase lifetimes. Its collective
    records the scope of the work it groups.
    """

    @classmethod
    def build(
        cls,
        lock: Value,
        collective: dict[CollectiveAxis, CollectiveLevel],
        body: Block | None = None,
        attrs: dict[str, object] | None = None,
        completion_locks: list[Value] | None = None,
    ) -> "AsyncOp":
        assert isinstance(lock.type, LockType), (
            f"AsyncOp: expected LockType; got {lock.type}"
        )
        if body is None:
            body = Block()
        elif body.arguments:
            raise ValueError(
                f"async: body block takes no arguments, got {len(body.arguments)}"
            )
        attrs = dict(attrs or {})
        attrs["collective"] = dict(collective)
        additional = list(completion_locks or [])
        if any(not isinstance(value.type, LockType) for value in additional):
            raise ValueError('additional completions must be locks')
        if len(set([lock, *additional])) != 1 + len(additional):
            raise ValueError('completion locks must be distinct')
        return cls(operands=[lock, *additional], results=[], attrs=attrs, blocks=[body])

    @property
    def completion_locks(self) -> list[Value]:
        """Independent events committed after the same group of MMA work.

        Each event has its own phase lifetime. Observing one completes the
        group's data accesses, but does not observe another event's phase.
        Additional events currently require single-CTA tcgen05 without a
        release relay; verification rejects other mechanisms.
        """
        return list(self.operands)

    @property
    def lock(self) -> Value:
        return self.operands[0]

    @lock.setter
    def lock(self, value: Value) -> None:
        self.operands[0] = value

    @property
    def body(self) -> Block:
        return self.blocks[0]

    @property
    def collective(self) -> dict[CollectiveAxis, CollectiveLevel]:
        return self.attrs["collective"]  # type: ignore[return-value]

    @property
    def extra_attrs(self) -> dict[str, object]:
        return {key: value for key, value in self.attrs.items() if key != "collective"}

    @property
    def is_tma_multicast(self) -> bool:
        return any(
            isinstance(op, (MoveOp, TmaMoveOp)) and op.multicast is True
            for op in self.body.ops
        )

    def print(self, p: Printer) -> None:
        p.write(f"{self.op_id}(")
        for index, lock in enumerate(self.completion_locks):
            if index:
                p.write(', ')
            lock.print(p)
        p.write(")")
        _print_collective(p, self.collective)
        p.write_extra_attrs(self.attrs, skip_keys=("collective",))
        p.write(" ")
        if len(self.body.ops) == 1:
            # Sugar: a single-op body prints inline, without braces.
            self.body.ops[0].print(p)
        else:
            self.body.print(p, skip_label=True)

    @classmethod
    def parse_infix(cls, results, prefix: str, p):  # type: ignore[override]
        if prefix != cls.OP_ID:
            raise ValueError(
                f"expected op {cls.OP_ID!r}, got {prefix!r} at pos {p.pos}"
            )
        p.read_literal("(")
        lock = Value.parse(p)
        additional = []
        while p.can_read_literal(','):
            p.read_literal(',')
            additional.append(Value.parse(p))
        p.read_literal(")")
        collective = _parse_collective(p)
        attrs = p.read_extra_attrs()
        if p.can_read_literal("{"):
            brace = p.read_literal("{")
            body = Block.parse(brace, p, arguments=[])
        else:
            # Sugar: a single op stands in for a one-op body block.
            body = Block(ops=[Op.parse(p)])
        return cls.build(
            lock,
            collective=collective,
            body=body,
            attrs=attrs,
            completion_locks=additional,
        )


@gpu_dialect.register_op("ptx_template")
class PTXTemplateOp(GpuOp):
    """PTX with explicit SSA inputs and outputs.

    ``pure=True`` promises deterministic register computation with no hidden
    reads, writes, synchronization, or control effects. Such templates can be
    shared and moved by CSE and LICM; ordinary templates remain effectful.
    """

    @classmethod
    def build(
        cls,
        operands: list[Value],
        result_types: list[Type],
        template: str,
        operand_names: list[str] | None = None,
        result_names: list[str] | None = None,
        description: str | None = None,
        attrs: dict[str, object] | None = None,
    ) -> "PTXTemplateOp":
        results = [Value(name=None, type=t) for t in result_types]
        a: dict[str, object] = {"template": template, **(attrs or {})}
        if operand_names is not None:
            a["operand_names"] = operand_names
        if result_names is not None:
            a["result_names"] = result_names
        if description is not None:
            a["description"] = description
        return cls(operands=operands, results=results, attrs=a)

    @property
    def template(self) -> str:
        return self.attrs["template"]  # type: ignore[return-value]

    @property
    def operand_names(self) -> list[str] | None:
        return self.attrs.get("operand_names")  # type: ignore[return-value]

    @property
    def result_names(self) -> list[str] | None:
        return self.attrs.get("result_names")  # type: ignore[return-value]

    @property
    def description(self) -> str | None:
        return self.attrs.get("description")  # type: ignore[return-value]

    @property
    def extra_attrs(self) -> dict[str, object]:
        return {
            k: v
            for k, v in self.attrs.items()
            if k not in ("template", "operand_names", "result_names", "description")
        }


@gpu_dialect.register_op("mma_descriptor_low")
class MmaDescriptorLowOp(PTXTemplateOp):
    """The low half of a tensor-core descriptor derived from a SMEM pointer."""


@gpu_dialect.register_op("mma_descriptor")
class MmaDescriptorOp(PTXTemplateOp):
    """A complete tensor-core descriptor derived from its low half."""


class MemTensorType(Type):
    """Common base for all tensor-typed memory: shape + dtype.

    Subclasses split along the addressing model:
      - AddrMemTensorType: byte-addressable linear memory (gmem, smem).
      - RegMemTensorType: SIMT-distributed registers (rmem, wrmem, wgrmem).

    All subclasses encode as `<NAME><N x M x ... x DTYPE [extra] attrs={...}>`,
    differing only in the `[extra]` clauses they print/parse (strides for
    AddrMemTensorType; layout/swizzle live in the generic attrs dict).
    """

    @classmethod
    def build(
        cls,
        sizes: Sequence[int | None],
        dtype: Type,
        attrs: dict[str, object] | None = None,
    ):
        return cls(
            attrs={
                "sizes": list(sizes),
                "dtype": dtype,
                **(attrs or {}),
            }
        )

    @property
    def sizes(self) -> tuple[int | None, ...]:
        return self.attrs["sizes"]  # type: ignore[return-value]

    @sizes.setter
    def sizes(
        self,
        value: list[int | None] | tuple[int | None, ...],
    ) -> None:
        self.attrs["sizes"] = list(value)

    @property
    def rank(self) -> int:
        return len(self.sizes)

    @property
    def num_elements(self) -> int | None:
        sizes = self.sizes
        if None in sizes:
            return None
        return math.prod(cast(tuple[int, ...], sizes))

    @property
    def is_dynamic(self) -> bool:
        return any(size is None for size in self.sizes)

    @property
    def dtype(self) -> Type:
        return self.attrs["dtype"]  # type: ignore[return-value]

    def print(self, p: Printer) -> None:
        p.write(self.name)
        p.write("<")
        p.write_shape(self.sizes, self.dtype)
        p.write_extra_attrs(self.attrs, skip_keys=("sizes", "dtype"))
        p.write(">")

    @classmethod
    def parse(cls, prefix: str, p):  # type: ignore[override]
        if prefix != cls.TYPE_ID:
            raise ValueError(
                f"expected type {cls.TYPE_ID!r}, got {prefix!r} at pos {p.pos}"
            )
        p.read_literal("<")
        sizes, dtype = p.read_shape_with_dtype()
        attrs = p.read_extra_attrs()
        p.read_literal(">")
        return cls(
            attrs={
                "sizes": sizes,
                "dtype": dtype,
                **attrs,
            }
        )


class AddrMemTensorType(MemTensorType):
    """Byte-addressable tensor: lives in linear memory with byte strides.

    Pointer arithmetic is meaningful here; tensors can alias by sharing
    address ranges; offset arithmetic uses byte strides.
    """

    @staticmethod
    def canonical_strides(
        sizes: Sequence[int | None],
        permutation: Sequence[int] | None = None,
    ) -> list[int | None]:
        """Dense strides in elements; logical dim i maps to permutation[i].

        Without a permutation, dimensions use row-major order.
        """
        dimensions = list(range(len(sizes)))
        if permutation is not None:
            if sorted(permutation) != dimensions:
                raise ValueError(
                    "permutation must contain each buffer dimension exactly once"
                )
            dimensions.sort(key=permutation.__getitem__)
        strides: list[int | None] = [None] * len(sizes)
        running: int | None = 1
        for dim in reversed(dimensions):
            strides[dim] = running
            size = sizes[dim]
            running = None if running is None or size is None else running * size
        return strides

    @property
    def is_canonical_strides(self) -> bool:
        return list(self.strides) == self.canonical_strides(list(self.sizes))

    @property
    def is_column_major_2d(self) -> bool:
        """Whether a rank-2 tensor is contiguous along its first dimension."""
        return self.rank == 2 and self.strides[0] == 1 and self.strides[1] != 1

    @classmethod
    def build(  # type: ignore[override]
        cls,
        sizes: Sequence[int | None],
        dtype: Type,
        strides: Sequence[int | None] | None = None,
        attrs: dict[str, object] | None = None,
    ):
        if strides is None:
            strides = cls.canonical_strides(sizes)
        return cls(
            attrs={
                "sizes": list(sizes),
                "dtype": dtype,
                "strides": list(strides),
                **(attrs or {}),
            }
        )

    @property
    def strides(self) -> tuple[int | None, ...]:
        """Per-dim stride in elements."""
        return tuple(self.attrs["strides"])  # type: ignore[arg-type]

    def write_strides(self, p: Printer) -> None:
        if not self.is_canonical_strides:
            p.write(" strides=")
            p.write_list_attr(list(self.strides))

    @staticmethod
    def read_strides(
        sizes: Sequence[int | None],
        p,
    ) -> list[int | None]:
        strides = list(AddrMemTensorType.canonical_strides(sizes))
        if p.can_read_literal("strides"):
            p.read_literal("strides")
            p.read_literal("=")
            strides = p.read_list_attr()
        return strides

    def print(self, p: Printer) -> None:
        p.write(self.name)
        p.write("<")
        p.write_shape(self.sizes, self.dtype)
        self.write_strides(p)
        p.write_extra_attrs(self.attrs, skip_keys=("sizes", "dtype", "strides"))
        p.write(">")

    @classmethod
    def parse(cls, prefix: str, p):  # type: ignore[override]
        if prefix != cls.TYPE_ID:
            raise ValueError(
                f"expected type {cls.TYPE_ID!r}, got {prefix!r} at pos {p.pos}"
            )
        p.read_literal("<")
        sizes, dtype = p.read_shape_with_dtype()
        strides = cls.read_strides(sizes, p)
        attrs = p.read_extra_attrs()
        p.read_literal(">")
        return cls(
            attrs={
                "sizes": sizes,
                "dtype": dtype,
                "strides": strides,
                **attrs,
            }
        )


class RegMemTensorType(MemTensorType):
    """Register-resident tensor: SIMT-distributed registers, no byte
    addressing. Storage is a fixed set of named registers per thread
    (rmem), warp (wrmem), or warp group (wgrmem); no pointer arithmetic,
    no aliasing.
    """


@gpu_dialect.register_type("gmem")
class GmemTensorType(AddrMemTensorType):
    """Global-memory tensor."""


@gpu_dialect.register_type("smem")
class SmemTensorType(AddrMemTensorType):
    """Shared-memory tensor (per-block)."""

    @classmethod
    def build(  # type: ignore[override]
        cls,
        sizes: Sequence[int],
        dtype: Type,
        strides: Sequence[int] | None = None,
        swizzle: str | None = None,
        attrs: dict[str, object] | None = None,
    ):
        if strides is None:
            canonical_strides = cls.canonical_strides(sizes)
            assert None not in canonical_strides
            strides = cast(list[int], canonical_strides)
        return cls(
            attrs={
                "sizes": list(sizes),
                "dtype": dtype,
                "strides": list(strides),
                "swizzle": swizzle,
                **(attrs or {}),
            }
        )

    @property
    def swizzle(self) -> str | None:
        swizzle = self.attrs["swizzle"]
        assert swizzle is None or isinstance(swizzle, str)
        return swizzle

    def print(self, p: Printer) -> None:
        p.write(self.name)
        p.write("<")
        p.write_shape(self.sizes, self.dtype)
        self.write_strides(p)
        if self.swizzle is not None:
            p.write(f' swizzle="{self.swizzle}"')
        p.write_extra_attrs(
            self.attrs,
            skip_keys=("sizes", "dtype", "strides", "swizzle"),
        )
        p.write(">")

    @classmethod
    def parse(cls, prefix: str, p):  # type: ignore[override]
        if prefix != cls.TYPE_ID:
            raise ValueError(
                f"expected type {cls.TYPE_ID!r}, got {prefix!r} at pos {p.pos}"
            )
        p.read_literal("<")
        sizes, dtype = p.read_shape_with_dtype()
        strides = cls.read_strides(sizes, p)
        swizzle: str | None = None
        if p.can_read_literal("swizzle"):
            p.read_literal("swizzle")
            p.read_literal("=")
            swizzle = p.read_str_attr()
        attrs = p.read_extra_attrs()
        p.read_literal(">")
        assert None not in sizes
        assert None not in strides
        return cls.build(
            cast(list[int], sizes),
            dtype,
            cast(list[int], strides),
            swizzle,
            attrs=attrs,
        )


@gpu_dialect.register_type("ptr")
class PtrType(Type):
    """Raw pointer into an address space (gmem or smem).

    Carries no shape or stride information — just an address.
    gmem pointers are 64-bit, smem pointers are 32-bit.
    """

    @classmethod
    def build(cls, space: str) -> "PtrType":
        assert space in ("gmem", "smem"), (
            f"PtrType: space must be 'gmem' or 'smem'; got {space!r}"
        )
        return cls(attrs={"space": space})

    @property
    def space(self) -> str:
        space = self.attrs["space"]
        assert isinstance(space, str)
        return space

    def print(self, p: Printer) -> None:
        p.write(f"ptr<{self.space}")
        p.write_extra_attrs(self.attrs, skip_keys=("space",))
        p.write(">")

    @classmethod
    def parse(cls, prefix: str, p) -> "PtrType":
        assert prefix == "ptr"
        p.read_literal("<")
        space = p.read_identifier()
        attrs = p.read_extra_attrs()
        p.read_literal(">")
        return cls(attrs={"space": space, **attrs})


@gpu_dialect.register_op("to_ptr")
class ToPtrOp(GpuOp):
    """Convert an addressable memory tensor to a raw pointer.

    Takes the base address of the tensor.
    """

    @classmethod
    def build(cls, arg: Value) -> "ToPtrOp":
        assert isinstance(arg.type, AddrMemTensorType), (
            f"ToPtrOp: expected addressable memory tensor; got {arg.type}"
        )
        if isinstance(arg.type, GmemTensorType):
            ptr_type = PtrType.build("gmem")
        else:
            ptr_type = PtrType.build("smem")
        result = Value(name=None, type=ptr_type)
        return cls(operands=[arg], results=[result])

    @property
    def arg(self) -> Value:
        return self.operands[0]

    def expr_str(self, prec=0, val_str=None) -> str:
        arg = _resolve_val_str(self.arg, 0, val_str)
        return f"to_ptr({arg})"


@gpu_dialect.register_op("ptr_add")
class PtrAddOp(GpuOp):
    """Add a byte offset to a pointer, returning a new pointer."""

    @classmethod
    def build(cls, ptr: Value, byte_offset: Value) -> "PtrAddOp":
        assert isinstance(ptr.type, PtrType), (
            f"PtrAddOp: expected PtrType; got {ptr.type}"
        )
        result = Value(name=None, type=ptr.type)
        return cls(operands=[ptr, byte_offset], results=[result])

    @property
    def ptr(self) -> Value:
        return self.operands[0]

    @property
    def byte_offset(self) -> Value:
        return self.operands[1]

    def expr_str(self, prec=0, val_str=None) -> str:
        p = _resolve_val_str(self.ptr, 1, val_str)
        off = _resolve_val_str(self.byte_offset, 1, val_str)
        s = f"{p} + {off}"
        if prec > 1:
            s = f"({s})"
        return s


@gpu_dialect.register_type("tma_desc")
class TmaDescType(Type):
    """TMA tensor map descriptor for bulk async copies (Hopper+).

    Wraps a `GmemTensorType` (global tensor shape/strides/dtype) and
    adds TMA-specific config: tile (box) shape, swizzle mode, and
    which kernel param (src) provides the base pointer at launch time.
    """

    @classmethod
    def build(
        cls,
        arg_idx: int,
        gmem_type: "GmemTensorType",
        tile_shape: list[int],
        swizzle: str | None = None,
        l2_promotion: str | None = None,
        attrs: dict[str, object] | None = None,
    ) -> "TmaDescType":
        attrs = dict(attrs or {})
        if "l2_promotion" in attrs:
            raise ValueError("pass l2_promotion as an explicit argument")
        if l2_promotion not in (None, "64B", "128B", "256B"):
            raise ValueError(f"unsupported TMA L2 promotion {l2_promotion!r}")
        if l2_promotion is not None:
            attrs["l2_promotion"] = l2_promotion
        return cls(
            attrs={
                "arg_idx": arg_idx,
                "gmem_type": gmem_type,
                "tile_shape": list(tile_shape),
                "swizzle": swizzle,
                **attrs,
            }
        )

    @property
    def arg_idx(self) -> int:
        arg_idx = self.attrs["arg_idx"]
        assert isinstance(arg_idx, int)
        return arg_idx

    @property
    def gmem_type(self) -> "GmemTensorType":
        gmem_type = self.attrs["gmem_type"]
        assert isinstance(gmem_type, GmemTensorType)
        return gmem_type

    @property
    def dtype(self) -> Type:
        return self.gmem_type.dtype

    @property
    def tile_sizes(self) -> tuple[int, ...]:
        tile_shape = self.attrs["tile_shape"]
        assert isinstance(tile_shape, list)
        assert all(isinstance(size, int) for size in tile_shape)
        return tuple(tile_shape)

    @property
    def tile_num_elements(self) -> int:
        return math.prod(self.tile_sizes)

    @property
    def l2_promotion(self) -> str | None:
        return self.attrs.get("l2_promotion")  # type: ignore[return-value]

    @property
    def swizzle(self) -> str | None:
        swizzle = self.attrs["swizzle"]
        assert swizzle is None or isinstance(swizzle, str)
        return swizzle

    def print(self, p: Printer) -> None:
        p.write(f"{self.name}<")
        p.write(f"arg_idx={self.arg_idx} ")
        self.gmem_type.print(p)
        p.write(" tile=")
        p.write_shape(self.tile_sizes)
        if self.swizzle is not None:
            p.write(f' swizzle="{self.swizzle}"')
        p.write_extra_attrs(
            self.attrs,
            skip_keys=("arg_idx", "gmem_type", "tile_shape", "swizzle"),
        )
        p.write(">")

    @classmethod
    def parse(cls, prefix: str, p) -> "TmaDescType":
        if prefix != cls.TYPE_ID:
            raise ValueError(
                f"expected type {cls.TYPE_ID!r}, got {prefix!r} at pos {p.pos}"
            )
        p.read_literal("<")
        p.read_literal("arg_idx")
        p.read_literal("=")
        arg_idx = p.read_int()
        gmem_prefix = p.read_identifier()
        gmem_type = GmemTensorType.parse(gmem_prefix, p)
        p.read_literal("tile")
        p.read_literal("=")
        tile_shape = p.read_shape()
        swizzle: str | None = None
        if p.can_read_literal("swizzle"):
            p.read_literal("swizzle")
            p.read_literal("=")
            swizzle = p.read_str_attr()
        attrs = p.read_extra_attrs()
        p.read_literal(">")
        l2_promotion = attrs.pop("l2_promotion", None)
        assert None not in tile_shape
        assert l2_promotion is None or isinstance(l2_promotion, str)
        return cls.build(
            arg_idx,
            gmem_type,
            cast(list[int], tile_shape),
            swizzle=swizzle,
            l2_promotion=l2_promotion,
            attrs=attrs,
        )


def is_column_major(tensor_type: Type) -> bool:
    """Whether a rank-2 address tensor is contiguous along its first dimension."""
    return (
        isinstance(tensor_type, AddrMemTensorType)
        and tensor_type.rank == 2
        and tensor_type.strides[0] == 1
        and tensor_type.strides[1] != 1
    )


def physical_layout(
    tensor_type: SmemTensorType | TmaDescType,
) -> tuple[int, str] | None:
    """Return validated ``(block_width, order)`` layout metadata."""
    layout = tensor_type.attrs.get("physical_layout")
    if layout is None:
        return None
    assert isinstance(layout, dict)
    block_width = layout.get("block_width")
    order = layout.get("order", "row_major")
    assert isinstance(block_width, int) and block_width > 0
    assert isinstance(order, str) and order in ("row_major", "block_major")
    return block_width, order


def stage_axis(tensor_type: SmemTensorType) -> int:
    """Axis along which consecutive stages of a 2-D shared bank stay contiguous.

    Row-major banks stack along rows; K-blocked and column-major (MN-major)
    banks stack along K.
    """
    layout = physical_layout(tensor_type)
    column_major = tensor_type.sizes[0] > 1 and tensor_type.strides[0] == 1
    return int(column_major or (layout is not None and layout[1] == "block_major"))


@gpu_dialect.register_type("rmem")
class RmemTensorType(RegMemTensorType):
    """Register-memory tensor (per-thread).

    Each thread independently holds the full tile in its own registers.
    There is no inter-lane sharing, so no layout policy is needed.
    """


@gpu_dialect.register_type("tmem")
class TmemTensorType(MemTensorType):
    """Blackwell tensor-memory allocation owned by one CTA or a CTA pair.

    Tensor memory has 128 lanes of 32-bit cells. Dense f32 accumulators use one
    tensor-memory column per logical output column; allocation is therefore
    explicit and constrained to the hardware's power-of-two column granularity.
    An M64 MMA uses the first 16 rows of each physical 32-row warp partition;
    an M128 MMA uses the whole partition. Both have four participating warps.
    With cta_group=2 the shape is the local M64/M128 shard of a paired M128/M256 MMA;
    both CTAs allocate the same columns and each drains its own output rows.
    """

    @classmethod
    def build(  # type: ignore[override]
        cls,
        sizes: Sequence[int],
        dtype: Type,
        columns: int | None = None,
        attrs: dict[str, object] | None = None,
    ):
        assert len(sizes) == 2, f"TmemTensorType: expected rank 2; got {sizes}"
        cta_group = (attrs or {}).get("cta_group", 1)
        assert type(cta_group) is int and cta_group in (1, 2), "TMEM supports one or two CTAs"
        columns = (
            max(32, 1 << (sizes[1] - 1).bit_length()) if columns is None else columns
        )
        assert columns in (32, 64, 128, 256, 512), (
            "TmemTensorType: columns must be a power of two in [32, 512]; "
            f"got {columns}"
        )
        assert sizes[0] in (64, 128) and 0 < sizes[1] <= columns, (
            "TMEM requires 64 or 128 logical rows and enough columns"
        )
        assert isinstance(dtype, F32Type), "TMEM accumulators require f32"
        result = cls(
            attrs={
                "sizes": list(sizes),
                "dtype": dtype,
                "columns": columns,
                **(attrs or {}),
            }
        )
        result.validate()
        return result

    def validate(self) -> None:
        """Check effective storage attributes, including after IR mutation."""
        sizes = self.attrs.get("sizes")
        if (not isinstance(sizes, (list, tuple)) or len(sizes) != 2
                or any(type(size) is not int for size in sizes)
                or sizes[0] not in (64, 128) or sizes[1] <= 0):
            raise ValueError("TMEM requires two integer dimensions with 64 or 128 rows and positive width")
        columns = self.attrs.get("columns")
        if type(columns) is not int or columns not in (32, 64, 128, 256, 512):
            raise ValueError("TMEM allocation columns must be an integer power of two in [32, 512]")
        if sizes[1] > columns:
            raise ValueError("TMEM logical width exceeds its allocation column capacity")
        group = self.attrs.get("cta_group", 1)
        if type(group) is not int or group not in (1, 2):
            raise ValueError("TMEM CTA group must be the integer one or two")
        if not isinstance(self.attrs.get("dtype"), F32Type):
            raise ValueError("TMEM accumulators require f32")

    @property
    def columns(self) -> int:
        return self.attrs["columns"]  # type: ignore[return-value]

    @property
    def cta_group(self) -> int:
        """CTAs sharing an MMA; sizes describe the local accumulator shard."""
        return self.attrs.get("cta_group", 1)  # type: ignore[return-value]

    def print(self, p: Printer) -> None:
        p.write(self.name)
        p.write("<")
        p.write_shape(self.sizes, self.dtype)
        if self.columns != self.sizes[1]:
            p.write(f" columns={self.columns}")
        p.write_extra_attrs(
            self.attrs,
            skip_keys=("sizes", "dtype", "columns"),
        )
        p.write(">")

    @classmethod
    def parse(cls, prefix: str, p):  # type: ignore[override]
        if prefix != cls.TYPE_ID:
            raise ValueError(
                f"expected type {cls.TYPE_ID!r}, got {prefix!r} at pos {p.pos}"
            )
        p.read_literal("<")
        sizes, dtype = p.read_shape_with_dtype()
        columns = sizes[1]
        if p.can_read_literal("columns"):
            p.read_literal("columns")
            p.read_literal("=")
            columns = p.read_int()
        attrs = p.read_extra_attrs()
        p.read_literal(">")
        return cls.build(sizes, dtype, columns=columns, attrs=attrs)


@gpu_dialect.register_type("wrmem")
class WrmemTensorType(RegMemTensorType):
    """Register-memory tensor collectively owned by one warp.

    Each lane holds the registers assigned to it by the producing operation;
    the logical value is the union of the 32 lane fragments.
    ``default`` is a placeholder layout whose mapping is not yet specified.
    """

    # TODO: Move warp-level MMA support from WgrmemTensorType to WrmemTensorType,
    # including the mma layout, bf16/f16 register mapping, matmul and elementwise
    # lowering, and memory effects.
    # TODO: Define the supported layout mappings and validate layout names.

    @classmethod
    def build(  # type: ignore[override]
        cls,
        sizes: list[int],
        dtype: Type,
        layout: str = "default",
        attrs: dict[str, object] | None = None,
    ):
        return cls(
            attrs={
                "sizes": list(sizes),
                "dtype": dtype,
                "layout": layout,
                **(attrs or {}),
            }
        )

    @property
    def layout(self) -> str:
        return self.attrs["layout"]  # type: ignore[return-value]

    def print(self, p: Printer) -> None:
        p.write(self.name)
        p.write("<")
        p.write_shape(self.sizes, self.dtype)
        p.write(f' layout="{self.layout}"')
        p.write_extra_attrs(
            self.attrs,
            skip_keys=("sizes", "dtype", "layout"),
        )
        p.write(">")

    @classmethod
    def parse(cls, prefix: str, p):  # type: ignore[override]
        if prefix != cls.TYPE_ID:
            raise ValueError(
                f"expected type {cls.TYPE_ID!r}, got {prefix!r} at pos {p.pos}"
            )
        p.read_literal("<")
        sizes, dtype = p.read_shape_with_dtype()
        p.read_literal("layout")
        p.read_literal("=")
        layout = p.read_str_attr()
        attrs = p.read_extra_attrs()
        p.read_literal(">")
        return cls.build(sizes, dtype, layout, attrs=attrs)


WGRMEM_LAYOUTS = (
    "mma", "wgmma_layout_0", "tcgen05_16x256b", "tcgen05_32x32b",
    "tcgen05_16x32bx2",
)


@gpu_dialect.register_type("wgrmem")
class WgrmemTensorType(RegMemTensorType):
    """Warp-group register-memory tensor.

    Logical tensor distributed across multiple warps. Each thread holds
    a fragment in its own registers; the full value is the union of all
    threads' fragments. `warps` specifies how many warps collectively
    own the value (1 for Volta mma.sync, 4 for Hopper wgmma and for
    Blackwell tensor-memory loads; eight warps can share an M64/M128 TMEM value).

    The ``layout`` attribute encodes the element-to-thread-register mapping.
    The mapping is determined by the instruction that writes the tensor.
    Supported layouts:
      - ``"mma"``: mma.sync m16n8k16, warps=1
      - ``"wgmma_layout_0"``: warp group MMA m64nNk16, warps=4
      - ``"tcgen05_16x256b"``: ``tcgen05.ld.16x256b`` from a 128-lane
        accumulator, warps=4. The m16n8 blocks of ``wgmma_layout_0``, but
        warp ``w`` owns rows ``32w`` to ``32w + 31``: tensor memory restricts
        each warp to its own 32-lane quarter.
      - ``"tcgen05_32x32b"``: ``tcgen05.ld.32x32b``, warps=4. Each thread
        owns one row, ``32 * warp + lane``, one register per column.
      - ``"tcgen05_16x32bx2"``: fixed x8 copies, warps=4. Lane ``l``
        owns row ``32w + l % 16`` and eight columns starting at
        ``8 * (l // 16)`` in each 16-column atom, then the next 16 rows.
    All lowerings that read from a wgrmem tensor (store, convert, matmul)
    must check the layout to emit correct code.
    """

    @classmethod
    def build(  # type: ignore[override]
        cls,
        sizes: list[int],
        dtype: Type,
        layout: str,
        warps: int = 1,
        attrs: dict[str, object] | None = None,
    ):
        assert layout in WGRMEM_LAYOUTS, (
            f"WgrmemTensorType: layout must be one of {WGRMEM_LAYOUTS}; "
            f"got {layout!r}"
        )
        return cls(
            attrs={
                "sizes": list(sizes),
                "dtype": dtype,
                "warps": warps,
                "layout": layout,
                **(attrs or {}),
            }
        )

    @property
    def warps(self) -> int:
        return self.attrs["warps"]  # type: ignore[return-value]

    @property
    def layout(self) -> str:
        return self.attrs["layout"]  # type: ignore[return-value]

    @property
    def num_elements_per_thread(self) -> int:
        num_elements = self.num_elements
        assert num_elements is not None
        return num_elements // (self.warps * 32)

    def print(self, p: Printer) -> None:
        p.write(self.name)
        p.write("<")
        p.write_shape(self.sizes, self.dtype)
        if self.warps != 1:
            p.write(f" warps={self.warps}")
        p.write(f' layout="{self.layout}"')
        p.write_extra_attrs(
            self.attrs,
            skip_keys=("sizes", "dtype", "warps", "layout"),
        )
        p.write(">")

    @classmethod
    def parse(cls, prefix: str, p):  # type: ignore[override]
        if prefix != cls.TYPE_ID:
            raise ValueError(
                f"expected type {cls.TYPE_ID!r}, got {prefix!r} at pos {p.pos}"
            )
        p.read_literal("<")
        sizes, dtype = p.read_shape_with_dtype()
        warps = 1
        if p.can_read_literal("warps"):
            p.read_literal("warps")
            p.read_literal("=")
            warps = p.read_literal_attr()
        p.read_literal("layout")
        p.read_literal("=")
        layout = p.read_str_attr()
        attrs = p.read_extra_attrs()
        p.read_literal(">")
        return cls.build(sizes, dtype, layout, warps=warps, attrs=attrs)


@gpu_dialect.register_op("for")
class ForOp(GpuOp):
    """Sequential loop over a 1D range: for (iv = lb to ub [step s])."""

    @classmethod
    def build(
        cls,
        lb: int,
        ub: int,
        step: int = 1,
        body: Block | None = None,
        attrs: dict[str, object] | None = None,
    ) -> "ForOp":
        if body is None:
            iv = Value(name=None, type=IndexType())
            body = Block(arguments=[iv])
        else:
            args = body.arguments
            if len(args) != 1:
                raise ValueError(
                    f"for: body block must have 1 argument, got {len(args)}"
                )
            if not isinstance(args[0].type, IndexType):
                raise ValueError(
                    f"for: body block argument must have IndexType, "
                    f"got {type(args[0].type).__name__}"
                )
        return cls(
            operands=[],
            results=[],
            attrs={
                "lb": lb,
                "ub": ub,
                "step": step,
                **(attrs or {}),
            },
            blocks=[body],
        )

    @property
    def lb(self) -> int:
        return self.attrs["lb"]  # type: ignore[return-value]

    @lb.setter
    def lb(self, value: int) -> None:
        self.attrs["lb"] = value

    @property
    def ub(self) -> int:
        return self.attrs["ub"]  # type: ignore[return-value]

    @ub.setter
    def ub(self, value: int) -> None:
        self.attrs["ub"] = value

    @property
    def step(self) -> int:
        return self.attrs["step"]  # type: ignore[return-value]

    @step.setter
    def step(self, value: int) -> None:
        self.attrs["step"] = value

    @property
    def trip_count(self) -> int:
        return max(0, (self.ub - self.lb + self.step - 1) // self.step)

    @property
    def extra_attrs(self) -> dict[str, object]:
        return {k: v for k, v in self.attrs.items() if k not in ("lb", "ub", "step")}

    @property
    def body(self) -> Block:
        return self.blocks[0]

    @property
    def iv(self) -> Value:
        return self.body.arguments[0]

    def print(self, p: Printer) -> None:
        p.write(f"{self.op_id} (")
        self.iv.print(p)
        p.write(f" = {self.lb} to {self.ub}")
        if self.step != 1:
            p.write(f" step {self.step}")
        p.write(")")
        p.write_extra_attrs(
            self.attrs,
            skip_keys=("lb", "ub", "step"),
        )
        p.write(" ")
        self.body.print(p, skip_label=True)

    @classmethod
    def parse_infix(cls, results, prefix: str, p):  # type: ignore[override]
        if prefix != cls.OP_ID:
            raise ValueError(
                f"expected op {cls.OP_ID!r}, got {prefix!r} at pos {p.pos}"
            )
        p.read_literal("(")
        iv = Value.parse(p)
        p.read_literal("=")
        lb = p.read_literal_attr()
        p.read_literal("to")
        ub = p.read_literal_attr()
        step = 1
        if p.can_read_literal("step"):
            p.read_literal("step")
            step = p.read_literal_attr()
        assert isinstance(lb, int)
        assert isinstance(ub, int)
        assert isinstance(step, int)
        p.read_literal(")")
        attrs = p.read_extra_attrs()
        brace = p.read_literal("{")
        body = Block.parse(brace, p, arguments=[iv])
        return cls.build(lb, ub, step, body=body, attrs=attrs)


@gpu_dialect.register_type("index")
class IndexType(Type):
    pass


@gpu_dialect.register_type("pred")
class PredicateType(Type):
    pass


@gpu_dialect.register_type("mma_desc")
class MmaDescriptorType(Type):
    """A 64-bit tensor-core shared-memory descriptor in registers."""


@gpu_dialect.register_type("f16")
class F16Type(Type):
    byte_size = 2


@gpu_dialect.register_type("bf16")
class BF16Type(Type):
    byte_size = 2


@gpu_dialect.register_type("f32")
class F32Type(Type):
    byte_size = 4


@gpu_dialect.register_type("f64")
class F64Type(Type):
    byte_size = 8


@gpu_dialect.register_op("constant")
class ConstantOp(GpuOp):
    """Produce an immutable floating-point tensor constant.

    A scalar payload is a splat; a list payload is flat row-major data. A
    rank-0 tensor is the canonical scalar data value. Unlike
    ``IndexConstantOp``, this operation represents numerical program data
    rather than an index used for addressing or control flow.
    """

    @classmethod
    def build(
        cls,
        value: int | float | list[int | float],
        result_type: MemTensorType,
    ) -> "ConstantOp":
        return cls(
            operands=[],
            results=[Value(name=None, type=result_type)],
            attrs={"value": value},
        )

    @property
    def value(self) -> int | float | list[int | float]:
        return cast(int | float | list[int | float], self.attrs["value"])

    @staticmethod
    def splat_value(value: Value) -> int | float | None:
        """The literal of the splat constant defining ``value``, if any."""
        if not isinstance(value.definition, ConstantOp):
            return None
        literal = value.definition.value
        return None if isinstance(literal, list) else literal

    @property
    def extra_attrs(self) -> dict[str, object]:
        return {key: value for key, value in self.attrs.items() if key != "value"}

    def print(self, p: Printer) -> None:
        self.results[0].print(p)
        p.write(f" = {self.op_id} ")
        p.write_attr(self.value)
        p.write_extra_attrs(self.attrs, skip_keys=("value",))

    @classmethod
    def parse_infix(
        cls,
        results: list[Value],
        prefix: str,
        p,
    ) -> "ConstantOp":  # type: ignore[override]
        if prefix != cls.OP_ID:
            raise ValueError(
                f"expected op {cls.OP_ID!r}, got {prefix!r} at pos {p.pos}"
            )
        if p.can_read_literal("("):
            p.read_literal("(")
            p.read_literal(")")
            attrs = p.read_extra_attrs()
            if "value" not in attrs:
                raise ValueError("constant requires a value")
            return cls(operands=[], results=results, attrs=attrs)
        value = p.read_attr()
        attrs = p.read_extra_attrs()
        if "value" in attrs:
            raise ValueError("constant value must not also appear in attrs")
        return cls(
            operands=[],
            results=results,
            attrs={"value": value, **attrs},
        )


@gpu_dialect.register_op("thread_id")
class ThreadIdOp(GpuOp):
    """Produce one axis of the thread index."""

    @classmethod
    def build(
        cls,
        axis: CollectiveAxis,
        attrs: dict[str, object] | None = None,
    ) -> "ThreadIdOp":
        attrs = dict(attrs or {})
        if "axis" in attrs:
            raise ValueError("pass axis as an explicit argument")
        axis_name = axis.name.lower()
        return cls(
            operands=[],
            results=[Value(name=f"t{axis_name}", type=IndexType())],
            attrs={"axis": axis_name, **attrs},
        )

    @property
    def axis(self) -> CollectiveAxis:
        axis = self.attrs["axis"]
        assert isinstance(axis, str)
        return CollectiveAxis[axis.upper()]

    @property
    def value(self) -> Value:
        return self.results[0]

    @property
    def extra_attrs(self) -> dict[str, object]:
        return {key: value for key, value in self.attrs.items() if key != "axis"}

    def print(self, p: Printer) -> None:
        self.value.print(p)
        p.write(f" = {self.op_id}.{self.axis.name.lower()}")
        p.write_extra_attrs(self.attrs, skip_keys=("axis",))

    @classmethod
    def parse_infix(
        cls,
        results: list[Value],
        prefix: str,
        p,
    ) -> "ThreadIdOp":  # type: ignore[override]
        if prefix != cls.OP_ID:
            raise ValueError(
                f"expected op {cls.OP_ID!r}, got {prefix!r} at pos {p.pos}"
            )
        p.read_literal(".")
        axis_name = p.read_identifier()
        try:
            axis = CollectiveAxis[axis_name.upper()]
        except KeyError as error:
            raise ValueError(f"invalid thread ID axis {axis_name!r}") from error
        attrs = p.read_extra_attrs()
        if "axis" in attrs:
            raise ValueError("thread ID axis must not also appear in attrs")
        return cls(
            operands=[],
            results=results,
            attrs={"axis": axis.name.lower(), **attrs},
        )


@gpu_dialect.register_op("block_id")
class BlockIdOp(GpuOp):
    """Produce one axis of the block index."""

    @classmethod
    def build(
        cls,
        axis: CollectiveAxis,
        attrs: dict[str, object] | None = None,
    ) -> "BlockIdOp":
        attrs = dict(attrs or {})
        if "axis" in attrs:
            raise ValueError("pass axis as an explicit argument")
        axis_name = axis.name.lower()
        return cls(
            operands=[],
            results=[Value(name=f"b{axis_name}", type=IndexType())],
            attrs={"axis": axis_name, **attrs},
        )

    @property
    def axis(self) -> CollectiveAxis:
        axis = self.attrs["axis"]
        assert isinstance(axis, str)
        return CollectiveAxis[axis.upper()]

    @property
    def value(self) -> Value:
        return self.results[0]

    @property
    def extra_attrs(self) -> dict[str, object]:
        return {key: value for key, value in self.attrs.items() if key != "axis"}

    def print(self, p: Printer) -> None:
        self.value.print(p)
        p.write(f" = {self.op_id}.{self.axis.name.lower()}")
        p.write_extra_attrs(self.attrs, skip_keys=("axis",))

    @classmethod
    def parse_infix(
        cls,
        results: list[Value],
        prefix: str,
        p,
    ) -> "BlockIdOp":  # type: ignore[override]
        if prefix != cls.OP_ID:
            raise ValueError(
                f"expected op {cls.OP_ID!r}, got {prefix!r} at pos {p.pos}"
            )
        p.read_literal(".")
        axis_name = p.read_identifier()
        try:
            axis = CollectiveAxis[axis_name.upper()]
        except KeyError as error:
            raise ValueError(f"invalid block ID axis {axis_name!r}") from error
        attrs = p.read_extra_attrs()
        if "axis" in attrs:
            raise ValueError("block ID axis must not also appear in attrs")
        return cls(
            operands=[],
            results=results,
            attrs={"axis": axis.name.lower(), **attrs},
        )


@gpu_dialect.register_op("cluster_block_ids")
class ClusterBlockIdsOp(GpuOp):
    """Produce the 3D CTA index within the enclosing cluster."""

    @classmethod
    def build(cls) -> "ClusterBlockIdsOp":
        idx = IndexType()
        return cls(
            operands=[],
            results=[Value(name=name, type=idx) for name in ["cbx", "cby", "cbz"]],
        )

    @property
    def x(self) -> Value:
        return self.results[0]

    @property
    def y(self) -> Value:
        return self.results[1]

    @property
    def z(self) -> Value:
        return self.results[2]


@gpu_dialect.register_op("warp_group_id")
class WarpGroupIdOp(GpuOp):
    """Produce the 3D warp group index within the block."""

    @classmethod
    def build(cls) -> "WarpGroupIdOp":
        idx = IndexType()
        return cls(
            operands=[],
            results=[Value(name=name, type=idx) for name in ["wgx", "wgy", "wgz"]],
        )

    @property
    def x(self) -> Value:
        return self.results[0]

    @property
    def y(self) -> Value:
        return self.results[1]

    @property
    def z(self) -> Value:
        return self.results[2]


@dataclass(frozen=True)
class HardwareLevelId:
    """An ID's raw operation, thread span, and the level that operation emits."""

    op_type: type[BlockIdOp | WarpGroupIdOp | ThreadIdOp]
    threads_per_id: int
    raw_level: CollectiveLevel


# Block IDs count the grid; the others count threads within a block. A warp
# ID derives from a raw thread ID, whereas a warp-group op already emits a
# group ID. Keep that distinction explicit so consumers can bound raw ops.
HW_LEVEL_IDS: dict[CollectiveLevel, HardwareLevelId] = {
    CollectiveLevel.BLOCK: HardwareLevelId(BlockIdOp, 1, CollectiveLevel.BLOCK),
    CollectiveLevel.WG: HardwareLevelId(WarpGroupIdOp, 128, CollectiveLevel.WG),
    CollectiveLevel.THREAD_32: HardwareLevelId(ThreadIdOp, 32, CollectiveLevel.THREAD),
    CollectiveLevel.THREAD: HardwareLevelId(ThreadIdOp, 1, CollectiveLevel.THREAD),
}

# Derived from the same metadata: aliases such as WARP and THREAD agree on
# the level of the raw op, independent of table order or thread scaling.
HW_ID_LEVELS = {spec.op_type: spec.raw_level for spec in HW_LEVEL_IDS.values()}


def build_hardware_id(
    level: CollectiveLevel, axis: CollectiveAxis
) -> tuple[list[Op], Value]:
    """Materialize one axis of a hardware ID using the shared level metadata."""
    spec = HW_LEVEL_IDS[level]
    op_type = spec.op_type
    if op_type in (BlockIdOp, ThreadIdOp):
        ids = op_type.build(axis)
        value = ids.value
    else:
        ids = WarpGroupIdOp.build()
        value = ids.results[axis]
    ops: list[Op] = [ids]
    raw_threads = HW_LEVEL_IDS[spec.raw_level].threads_per_id
    divisor = spec.threads_per_id // raw_threads
    if divisor != 1:
        assert axis == CollectiveAxis.X
        constant = IndexConstantOp.build(divisor)
        divided = IndexDivOp.build(value, constant.result())
        ops.extend([constant, divided])
        value = divided.result()
    return ops, value


def launch_extent(
    kernel: KernelOp,
    level: CollectiveLevel,
    axis: CollectiveAxis,
) -> int | None:
    """How many ``level`` IDs ``kernel`` launches along ``axis``, if known."""
    threads = HW_LEVEL_IDS[level].threads_per_id
    if level == CollectiveLevel.BLOCK:
        return kernel.grid_dim[axis]
    extent = kernel.block_dim[axis]
    if threads == 1 or extent is None:
        return extent
    return -(-extent // threads) if axis == CollectiveAxis.X else None


def require_launch_extent(
    kernel: KernelOp,
    level: CollectiveLevel,
    axis: CollectiveAxis,
    count: int,
) -> None:
    """Make ``kernel`` launch ``count`` ``level`` IDs along ``axis``."""
    threads = HW_LEVEL_IDS[level].threads_per_id
    assert threads == 1 or axis == CollectiveAxis.X, (
        "warps and warp groups are numbered along x"
    )
    is_grid = level == CollectiveLevel.BLOCK
    dims = list(kernel.grid_dim if is_grid else kernel.block_dim)
    if dims[axis] not in (None, count * threads):
        raise ValueError(f"launch dim conflict: {dims[axis]} vs {count * threads}")
    dims[axis] = count * threads
    if is_grid:
        kernel.grid_dim = dims
    else:
        kernel.block_dim = dims


@gpu_dialect.register_op("index_constant")
class IndexConstantOp(GpuOp):
    """Produce a constant index value."""

    @classmethod
    def build(cls, value: int) -> "IndexConstantOp":
        result = Value(name=f"c{value}", type=IndexType())
        return cls(operands=[], results=[result], attrs={"value": value})

    @property
    def value(self) -> int:
        value = self.attrs["value"]
        assert isinstance(value, int)
        return value

    @property
    def extra_attrs(self) -> dict[str, object]:
        return {key: value for key, value in self.attrs.items() if key != "value"}

    def expr_str(self, prec=0, val_str=None) -> str:
        return str(self.value)


@gpu_dialect.register_op("index_lt")
class IndexLtOp(GpuOp):
    """Compare two index values using unsigned less-than."""

    @classmethod
    def build(cls, lhs: Value, rhs: Value) -> "IndexLtOp":
        assert isinstance(lhs.type, IndexType), (
            f"IndexLtOp: expected IndexType lhs; got {lhs.type}"
        )
        assert isinstance(rhs.type, IndexType), (
            f"IndexLtOp: expected IndexType rhs; got {rhs.type}"
        )
        return cls(
            operands=[lhs, rhs],
            results=[Value(name=None, type=PredicateType())],
        )

    @property
    def lhs(self) -> Value:
        return self.operands[0]

    @property
    def rhs(self) -> Value:
        return self.operands[1]


def _resolve_val_str(v, prec, val_str):
    """Resolve a value to a string. Try val_str first, then expr_str on the definition."""
    if hasattr(v, "definition") and hasattr(v.definition, "expr_str"):
        return v.definition.expr_str(prec, val_str)
    if val_str is not None:
        s = val_str(v, prec)
        if s is not None:
            return s
    return "?"


def _binop_expr_str(op, operand, prec, parent_prec, val_str):
    """Helper for binary index op expr_str with precedence."""
    lhs = _resolve_val_str(op.lhs, prec, val_str)
    rhs = _resolve_val_str(op.rhs, prec + 1, val_str)
    s = f"{lhs} {operand} {rhs}"
    if parent_prec > prec:
        s = f"({s})"
    return s


@gpu_dialect.register_op("index_add")
class IndexAddOp(GpuOp):
    """Add two index values: result = lhs + rhs."""

    @classmethod
    def build(cls, lhs: Value, rhs: Value) -> "IndexAddOp":
        result = Value(name=None, type=IndexType())
        return cls(operands=[lhs, rhs], results=[result])

    @property
    def lhs(self) -> Value:
        return self.operands[0]

    @property
    def rhs(self) -> Value:
        return self.operands[1]

    def expr_str(self, prec=0, val_str=None) -> str:
        return _binop_expr_str(self, "+", 1, prec, val_str)


@gpu_dialect.register_op("index_mul")
class IndexMulOp(GpuOp):
    """Multiply two index values: result = lhs * rhs."""

    @classmethod
    def build(cls, lhs: Value, rhs: Value) -> "IndexMulOp":
        result = Value(name=None, type=IndexType())
        return cls(operands=[lhs, rhs], results=[result])

    @property
    def lhs(self) -> Value:
        return self.operands[0]

    @property
    def rhs(self) -> Value:
        return self.operands[1]

    def expr_str(self, prec=0, val_str=None) -> str:
        return _binop_expr_str(self, "*", 3, prec, val_str)


@gpu_dialect.register_op("index_div")
class IndexDivOp(GpuOp):
    """Unsigned integer division: result = lhs / rhs."""

    @classmethod
    def build(cls, lhs: Value, rhs: Value) -> "IndexDivOp":
        result = Value(name=None, type=IndexType())
        return cls(operands=[lhs, rhs], results=[result])

    @property
    def lhs(self) -> Value:
        return self.operands[0]

    @property
    def rhs(self) -> Value:
        return self.operands[1]

    def expr_str(self, prec=0, val_str=None) -> str:
        return _binop_expr_str(self, "/", 2, prec, val_str)


@gpu_dialect.register_op("index_mod")
class IndexModOp(GpuOp):
    """Unsigned integer remainder: result = lhs % rhs."""

    @classmethod
    def build(cls, lhs: Value, rhs: Value) -> "IndexModOp":
        result = Value(name=None, type=IndexType())
        return cls(operands=[lhs, rhs], results=[result])

    @property
    def lhs(self) -> Value:
        return self.operands[0]

    @property
    def rhs(self) -> Value:
        return self.operands[1]

    def expr_str(self, prec=0, val_str=None) -> str:
        return _binop_expr_str(self, "%", 2, prec, val_str)


@gpu_dialect.register_op("select")
class SelectOp(GpuOp):
    """Pick one of several values by index: ``result = cases[index]``.

    Introduced to name a choice the IR cannot yet make statically -- notably
    "which of N buffers does this loop iteration use". Folding collapses it as
    soon as the index is known, which is the only form the PTX backend can
    lower: there is no runtime selection between SSA values.
    """

    @classmethod
    def build(cls, index: Value, cases: list[Value]) -> "SelectOp":
        assert cases, "select needs at least one case"
        assert all(case.type == cases[0].type for case in cases), (
            f"select: cases disagree on type, got {[c.type for c in cases]}"
        )
        result = Value(name=None, type=cases[0].type)
        return cls(operands=[index, *cases], results=[result])

    @property
    def index(self) -> Value:
        return self.operands[0]

    @property
    def cases(self) -> list[Value]:
        return self.operands[1:]


@gpu_dialect.register_op("predicate")
class PredicateOp(GpuOp):
    """Compose scalar scheduling guards without converting them to indices."""

    @classmethod
    def build(cls, kind: str, *operands: Value) -> "PredicateOp":
        assert kind in ("and", "or", "not")
        assert len(operands) == (1 if kind == "not" else 2)
        assert all(isinstance(value.type, PredicateType) for value in operands)
        return cls(operands=list(operands), results=[Value(name=None, type=PredicateType())],
                   attrs={"kind": kind})


@gpu_dialect.register_op("operand_pipeline")
class OperandPipelineOp(GpuOp):
    """A completed operand pipeline, represented by a serial K iteration.

    The body contains a load/await and MMA/await pair. Execution completes all
    iterations before returning, including a collective publication. Its late
    lowering may overlap those iterations using distinct operand/event banks.
    """

    @classmethod
    def build(cls, loop: ForOp, depth: int):
        return cls(
            operands=[],
            results=[],
            blocks=[loop.body],
            attrs={**loop.attrs, "depth": depth},
        )

    @property
    def body(self):
        return self.blocks[0]


@gpu_dialect.register_op("persistent_pipeline")
class PersistentPipelineOp(GpuOp):
    """A completed persistent schedule, with private operand/frame events.

    The body is the serial output-job schedule. Like operand_pipeline, its
    late implementation may overlap work, but leaves no asynchronous tensor
    access outstanding at the boundary. Operand zero is the TMEM arena; both
    accumulator slots belong to this completed region.
    """

    @classmethod
    def build(cls, loop, arena, depth):
        return cls(operands=[arena], results=[], blocks=[Block(ops=[loop])],
                   attrs={"depth": depth})

    @property
    def body(self):
        return self.blocks[0]


@gpu_dialect.register_op("lock_view")
class LockViewOp(GpuOp):
    """One physical event and explicit expected phase in an event allocation."""

    @classmethod
    def build(cls, arena: Value, index: Value, phase: Value):
        if (
            not isinstance(arena.type, LockType)
            or not arena.type.is_event
            or type(arena.type.attrs.get("count", 1)) is not int
            or arena.type.attrs.get("count", 1) < 1
            or arena.type.attrs.get("count", 1) == 1 and not (
                isinstance(index.definition, IndexConstantOp) and index.definition.value == 0)
            or not isinstance(index.type, IndexType)
            or not isinstance(phase.type, IndexType)
        ):
            raise ValueError(
                "event view requires an event allocation and valid index/phase values"
            )
        typ = LockType.build(
            arena.type.kind,
            {k: v for k, v in arena.type.attrs.items() if k not in ("kind", "count")},
        )
        return cls(operands=[arena, index, phase], results=[Value(name=None, type=typ)])


def root_buffers(value: Value) -> set[Value]:
    """Return every physical buffer that may underlie ``value``."""
    definition = value.definition
    if isinstance(definition, ReinterpretOp):
        return root_buffers(definition.arg)
    if isinstance(definition, (ReshapeOp, TileOp)):
        return root_buffers(definition.arg)
    if isinstance(definition, SelectOp):
        return {root for case in definition.cases for root in root_buffers(case)}
    if isinstance(definition, ToPtrOp):
        return root_buffers(definition.arg)
    if isinstance(definition, PtrAddOp):
        return root_buffers(definition.ptr)
    if isinstance(value.type, (MemTensorType, TmaDescType)):
        return {value}
    return set()


def root_buffer(value: Value) -> Value | None:
    """Return the unique physical buffer underlying ``value``, if any."""
    roots = root_buffers(value)
    assert len(roots) <= 1, f"root_buffer: {value} has multiple root buffers: {roots}"
    return next(iter(roots), None)


class CollectiveScope(enum.IntEnum):
    r"""The granularity at which an effect is completely independent of concurrent
    operations. A partial order, not a chain. ``BLOCK_LEADER`` is work at block
    scope but performed exclusively by thread 0, e.g. a TMA.
    ``CLUSTER_LEADER`` is the corresponding single issuer acting for a cluster,
    so ``BLOCK_LEADER <= CLUSTER_LEADER``. They coincide operationally for a
    single-CTA cluster but remain distinct lattice elements. ``BLOCK`` (all
    threads in one CTA) and ``CLUSTER_LEADER`` (one issuer for the cluster) are
    incomparable::

             GRID
              |
           CLUSTER
           /       \
        BLOCK   CLUSTER_LEADER
        /   \       |
 WARPGROUP   BLOCK_LEADER
        |       |
      WARP      |
         \     /
          THREAD
    """

    THREAD = 0
    WARP = 1
    WARPGROUP = 2
    BLOCK_LEADER = 3
    BLOCK = 4
    CLUSTER_LEADER = 5
    CLUSTER = 6
    GRID = 7

    def join(self, other: CollectiveScope) -> CollectiveScope:
        """The join (least upper bound) on the CollectiveScope lattice."""
        common_upper_bounds = [
            scope for scope in CollectiveScope if self.leq(scope) and other.leq(scope)
        ]
        least_upper_bounds = [
            candidate
            for candidate in common_upper_bounds
            if all(candidate.leq(scope) for scope in common_upper_bounds)
        ]
        assert len(least_upper_bounds) == 1, (
            f"CollectiveScope has no unique join for {self!r} and {other!r}"
        )
        return least_upper_bounds[0]

    def leq(self, other: CollectiveScope) -> bool:
        """The partial order (<=) of the CollectiveScope lattice."""
        return self == other or any(
            upper.leq(other) for upper in _COLLECTIVE_SCOPE_IMMEDIATE_UPPER_BOUNDS[self]
        )


_COLLECTIVE_SCOPE_IMMEDIATE_UPPER_BOUNDS = {
    CollectiveScope.THREAD: (
        CollectiveScope.WARP,
        CollectiveScope.BLOCK_LEADER,
    ),
    CollectiveScope.WARP: (CollectiveScope.WARPGROUP,),
    CollectiveScope.WARPGROUP: (CollectiveScope.BLOCK,),
    CollectiveScope.BLOCK_LEADER: (
        CollectiveScope.BLOCK,
        CollectiveScope.CLUSTER_LEADER,
    ),
    CollectiveScope.BLOCK: (CollectiveScope.CLUSTER,),
    CollectiveScope.CLUSTER_LEADER: (CollectiveScope.CLUSTER,),
    CollectiveScope.CLUSTER: (CollectiveScope.GRID,),
    CollectiveScope.GRID: (),
}


def _type_collective_scope(t: Type) -> CollectiveScope:
    if isinstance(t, RmemTensorType):
        return CollectiveScope.THREAD
    if isinstance(t, WrmemTensorType):
        return CollectiveScope.WARP
    if isinstance(t, WgrmemTensorType):
        return CollectiveScope.BLOCK if t.warps > 4 else CollectiveScope.WARPGROUP
    if isinstance(t, (SmemTensorType, TmemTensorType)):
        return CollectiveScope.BLOCK
    if isinstance(t, GmemTensorType):
        return CollectiveScope.GRID
    raise NotImplementedError(
        f"_type_collective_scope: unmodeled buffer type {type(t).__name__}"
    )


@dataclass(frozen=True)
class MemoryEffect:
    """A memory access before its view is resolved to physical roots."""

    kind: Literal["R", "W"]
    value: Value
    scope: CollectiveScope
    tiling_scheme: int | None = None
    # Execution identity is separate from the physical collective extent.
    # Only leader scopes carry an elected issuer; other scopes remain shared.
    issuer_warp: int | None = None
    participant_warps: frozenset[int] | None = None

    _tiling_scheme_id_counter: ClassVar[Iterator[int]] = itertools.count()

    @classmethod
    def fresh_tiling_scheme_id(cls) -> int:
        return next(cls._tiling_scheme_id_counter)

    @property
    def roots(self) -> set[Value]:
        if isinstance(self.value.type, LockType):
            return {self.value}
        return root_buffers(self.value)


    @property
    def memory_region(self) -> tuple[int, int] | None:
        """A conservative static interval in one physical arena's units."""
        return static_tmem_columns(self.value)


def static_columns(value: Value, whole: Value | None = None) -> tuple[int, int] | None:
    """Static last-dimension interval of a view that keeps every other extent.

    The interval is relative to ``whole``, or else to the view's sole
    allocation, which must contain it. Dynamic indices, partial leading
    extents, casts and other producers remain unknown. Explicit native TMEM
    views also preserve column intervals when selecting M64 from an M128 arena.
    """
    typ = value.type
    assert isinstance(typ, MemTensorType)
    if not typ.rank:
        return (0, 1) if value is whole else None
    offset, width = 0, typ.sizes[-1]
    while value is not whole and isinstance(tile := value.definition, TileOp):
        sizes, indices = value.type.sizes, tile.static_indices
        native_rows = (
            isinstance(value.type, TmemTensorType)
            and isinstance(tile.arg.type, TmemTensorType)
            and tile.attrs.get('native_tmem_view') is True
            and tile.arg.type.sizes[0] == 128 and sizes[0] in (64,128)
            and value.type.cta_group == tile.arg.type.cta_group
        )
        if (any(i != 0 for i in indices[:-1]) or (list(sizes[:-1]) != list(tile.arg.type.sizes[:-1]) and not native_rows)
                or indices[-1] is None or indices[-1] < 0 or sizes[-1] is None):
            return None
        offset += indices[-1] * sizes[-1]
        value = tile.arg
    if width is None or value is not whole and (
            whole is not None or not isinstance(value.definition, AllocOp)
            or offset + width > value.type.sizes[-1]):
        return None
    return offset, offset + width


def static_tmem_columns(value: Value) -> tuple[int, int] | None:
    """Proven static columns of a TMEM view within its opt-in arena, or unknown."""
    root = value.definition
    while isinstance(root, TileOp):
        root = root.arg.definition
    if (not isinstance(value.type, TmemTensorType) or not isinstance(root, AllocOp)
            or not root.attrs.get('track_column_regions')):
        return None
    return static_columns(value)


def memory_regions_may_overlap(a: tuple[int, int] | None, b: tuple[int, int] | None) -> bool:
    return a is None or b is None or not (a[1] <= b[0] or b[1] <= a[0])


def memory_effects_may_alias(first: MemoryEffect, second: MemoryEffect) -> bool:
    return bool(first.roots & second.roots) and memory_regions_may_overlap(
        first.memory_region, second.memory_region)


def _memory_effect(
    kind: Literal["R", "W"],
    value: Value,
    scope: CollectiveScope,
    tiling_scheme: int | None = None,
    issuer_warp: int = 0,
) -> list[MemoryEffect]:
    leader = scope in (CollectiveScope.BLOCK_LEADER, CollectiveScope.CLUSTER_LEADER)
    return [MemoryEffect(kind, value, scope, tiling_scheme, issuer_warp if leader else None)]


def execution_issuer_warp(op: Op) -> int:
    """The elected issuing warp of an ordinary TMA/tcgen05 async operation.

    A group inherits its members' identity and cannot combine different
    issuers. The attribute is ordinary scheduling metadata on move/matmul;
    memory arenas and completion mechanisms remain unchanged.
    """
    explicit = op.attrs.get('issuer_warp')
    if isinstance(op, AsyncOp):
        members = {execution_issuer_warp(inner) for inner in op.body.ops}
        if len(members) != 1:
            raise ValueError('an async group requires one issuing warp')
        [inherited] = members
        if explicit is not None and explicit != inherited:
            raise ValueError('async issuing warp differs from its members')
        return inherited
    issuer = 0 if explicit is None else explicit
    if not isinstance(issuer, int) or isinstance(issuer, bool) or issuer < 0:
        raise ValueError('issuer_warp must be a nonnegative integer')
    return issuer


def _tensor_memory_or_thread_scope(value: Value) -> CollectiveScope:
    """Scope of a compute op's destination access.

    Each thread updates its own registers, but tensor memory is shared by the
    block: one thread's MMA reads and writes the whole accumulator.
    """
    if isinstance(value.type, TmemTensorType):
        return CollectiveScope.BLOCK
    return CollectiveScope.THREAD


def _resolve_tma_descriptor(op: TmaMoveOp, value: Value) -> Value:
    if not isinstance(value.type, TmaDescType):
        return value
    kernel = find_ancestor_of_type(op, KernelOp)
    if kernel is None:
        return value
    return kernel.body.arguments[value.type.arg_idx]


def execution_warps(op: Op) -> frozenset[int] | None:
    """Local warp participants; physical memory scope remains independent."""
    raw = op.attrs.get("participant_warps")
    if raw is None:
        return None
    kernel = find_ancestor_of_type(op, KernelOp)
    if kernel is None or kernel.block_dim[1:] != (1, 1) or not is_warp_list(raw, kernel):
        raise ValueError("participant_warps must list distinct launched warps in a one-dimensional CTA")
    return frozenset(raw)


def is_warp_list(raw: object, kernel: KernelOp) -> bool:
    """Whether ``raw`` is a nonempty list of distinct launched warps."""
    return (isinstance(raw, (tuple, list)) and bool(raw)
            and all(type(w) is int and 0 <= w < kernel.num_threads // 32 for w in raw)
            and len(set(raw)) == len(raw))


def memory_effects(op: Op) -> list[MemoryEffect] | None:
    effects = _memory_effects(op)
    actors = execution_warps(op)
    if actors is not None and effects is not None:
        return [replace(effect, participant_warps=actors) for effect in effects]
    return effects


def _memory_effects(op: Op) -> list[MemoryEffect] | None:
    """Best-effort memory effect summary for ``op``.

    Each effect retains the accessed view so consumers can recover its precise
    region. ``effect.roots`` provides its underlying allocations/arguments for
    conservative alias checks. A non-null ``tiling_scheme`` identifies a family
    of accesses known to be pairwise disjoint.

    Returns ``None`` for ops we don't know how to model; callers must treat that
    as a worst-case conflict.
    """
    if isinstance(op, AllocOp) and isinstance(op.result().type, LockType):
        # Initializing a lock writes it; every later use reads it.
        scope = _lock_scope(op.result())
        return [] if scope is None else _memory_effect("W", op.result(), scope)
    if isinstance(op, AllocOp) and isinstance(op.result().type, TmemTensorType):
        return _memory_effect("W", op.result(), CollectiveScope.BLOCK)
    if isinstance(op, DeallocOp):
        # Paired TMEM deallocation requires both CTA issuers to observe all
        # TMEM accesses before collectively freeing the allocation. A local
        # block rendezvous does not publish the peer CTA's completed loads.
        paired = isinstance(op.value.type, TmemTensorType) and op.value.type.cta_group == 2
        return _memory_effect("W", op.value, CollectiveScope.CLUSTER_LEADER if paired else CollectiveScope.BLOCK)
    if is_side_effect_free(op):
        return []
    if isinstance(op, MoveOp):
        # A TMA move is issued by t0 of its block, or by t0 of cluster rank 0
        # for multicast. A cooperative move writes at the buffer's own scope.
        src_scope = (
            CollectiveScope.THREAD
            if isinstance(op.src.type, WgrmemTensorType)
            else _type_collective_scope(op.src.type)
        )
        # TODO: Derive the issuing scope from ``op.collective`` once collective
        # levels can express leader-only execution. For now, the destination
        # memory space distinguishes a TMA load from a store, while ``multicast``
        # distinguishes the cluster leader from an ordinary block leader.
        if op.multicast is True or op.attrs.get("cta_group", 1) == 2:
            dst_scope = CollectiveScope.CLUSTER_LEADER
        elif op.attrs.get("tma") and isinstance(op.dst.type, SmemTensorType):
            dst_scope = CollectiveScope.BLOCK_LEADER
        elif isinstance(op.dst.type, WgrmemTensorType):
            dst_scope = CollectiveScope.THREAD
        else:
            dst_scope = _type_collective_scope(op.dst.type)
        return _memory_effect(
            "W",
            op.dst,
            dst_scope,
            cast(int | None, op.attrs.get("dst_tiling_scheme")),
            execution_issuer_warp(op),
        ) + _memory_effect(
            "R",
            op.src,
            src_scope,
            cast(int | None, op.attrs.get("src_tiling_scheme")),
            execution_issuer_warp(op),
        )
    if isinstance(op, TmaMoveOp):
        # A block leader issues ordinary TMA, while the cluster leader issues
        # multicast. Global memory is shared across the grid. The descriptor is
        # metadata, so resolve it to the underlying kernel argument.
        dst_scope = (
            CollectiveScope.CLUSTER_LEADER
            if op.multicast is True or op.attrs.get("cta_group", 1) == 2
            else CollectiveScope.BLOCK_LEADER
            if isinstance(op.dst.type, SmemTensorType)
            else CollectiveScope.GRID
        )
        src_scope = (
            CollectiveScope.BLOCK_LEADER
            if isinstance(op.src.type, SmemTensorType)
            else CollectiveScope.GRID
        )
        return _memory_effect(
            "W",
            _resolve_tma_descriptor(op, op.dst),
            dst_scope,
            cast(int | None, op.attrs.get("dst_tiling_scheme")),
            execution_issuer_warp(op),
        ) + _memory_effect(
            "R",
            _resolve_tma_descriptor(op, op.src),
            src_scope,
            cast(int | None, op.attrs.get("src_tiling_scheme")),
            execution_issuer_warp(op),
        )
    if isinstance(op, MatmulOp):
        # The wgmma accumulator (dst) is per-thread registers -> THREAD.
        dst_scope = _tensor_memory_or_thread_scope(op.dst)
        paired = isinstance(op.dst.type, TmemTensorType) and op.dst.type.cta_group == 2
        if paired:
            dst_scope = CollectiveScope.CLUSTER
        init_effects = (
            []
            if op.init is None
            else _memory_effect(
                "R",
                op.init,
                _type_collective_scope(op.init.type),
            )
        )
        return (
            _memory_effect(
                "R",
                op.lhs,
                CollectiveScope.CLUSTER_LEADER if paired and isinstance(op.lhs.type, SmemTensorType) else _type_collective_scope(op.lhs.type),
                cast(int | None, op.attrs.get("lhs_tiling_scheme")),
            )
            + _memory_effect(
                "R",
                op.rhs,
                CollectiveScope.CLUSTER_LEADER if paired and isinstance(op.rhs.type, SmemTensorType) else _type_collective_scope(op.rhs.type),
                cast(int | None, op.attrs.get("rhs_tiling_scheme")),
            )
            + init_effects
            + _memory_effect(
                "R",
                op.dst,
                dst_scope,
                cast(int | None, op.attrs.get("dst_tiling_scheme")),
            )
            + _memory_effect(
                "W",
                op.dst,
                dst_scope,
                cast(int | None, op.attrs.get("dst_tiling_scheme")),
            )
        )
    if isinstance(op, ElementwiseOp):
        effects = _memory_effect("W", op.dst, _tensor_memory_or_thread_scope(op.dst))
        for i in range(op.num_srcs):
            effects += _memory_effect(
                "R",
                op.src(i),
                CollectiveScope.THREAD,
            )
        return effects
    if isinstance(op, ReduceOp):
        # Register accumulators are independently read and updated by each
        # thread; the source determines whether the reduction is collective.
        dst_scope = (
            CollectiveScope.THREAD
            if isinstance(
                op.dst.type,
                (RmemTensorType, WrmemTensorType, WgrmemTensorType),
            )
            else _type_collective_scope(op.dst.type)
        )
        effects = [] if op.init is not None else _memory_effect("R", op.dst, dst_scope)
        return (
            effects
            + _memory_effect("W", op.dst, dst_scope)
            + _memory_effect(
                "R",
                op.src,
                _type_collective_scope(op.src.type),
            )
        )
    if isinstance(op, AwaitOp):
        # An await's effects are the union of its async peers' — the async starts
        # sharing its lock — found directly via the lock's use-list, no scan.
        # These reserve scheduling hazards, rather than assert completion.
        # In particular, keep destination writes here for source-only bulk
        # waits: removing them would permit unsafe motion across consumers
        # or overlapping stores. SyncAnalysis distinguishes their retirement.
        peers = [u for u in op.lock.users() if isinstance(u, (AsyncOp, TmaMoveOp))]
        if not peers:
            return None
        effects = []
        for peer in peers:
            peer_effects = memory_effects(peer)
            if peer_effects is None:
                return None
            if op.lock.type.attrs.get('completion_role') == 'result':
                peer_effects = [effect for effect in peer_effects
                    if effect.kind == 'W' and isinstance(effect.value.type, TmemTensorType)]
            effects.extend(peer_effects)
        return effects
    if isinstance(op, (OperandPipelineOp, PersistentPipelineOp)):
        # The serial body defines synchronous boundary effects. Event storage
        # is private to the implementation, not an outstanding outer effect.
        effects = []
        for inner in op.body.ops:
            summary = memory_effects(inner)
            if summary is None:
                return None
            effects.extend(
                effect
                for effect in summary
                if not isinstance(effect.value.type, LockType)
            )
        if isinstance(op, PersistentPipelineOp):
            effects.extend(_memory_effect("W", op.operands[0], CollectiveScope.BLOCK))
        return effects
    if isinstance(op, (ForOp, IfOp, AsyncOp, KernelOp)):
        effects: list[MemoryEffect] = []
        if isinstance(op, AsyncOp):
            for lock in op.completion_locks:
                scope = _lock_scope(lock)
                if scope is None:
                    continue
                # TMA/tcgen05 event access belongs to the elected issuer;
                # completion observations are modeled separately by awaits.
                # Issuing a new phase writes the completion event. An await's
                # per-thread phase observations must reach this issuer before
                # it can reuse the event; engine completion alone is weaker.
                issuer = (CollectiveScope.CLUSTER_LEADER
                          if lock.type.cta_group == 2 or lock_has_tma_multicast(lock)
                          else CollectiveScope.BLOCK_LEADER)
                effects.extend(_memory_effect("R", lock, issuer if lock.type.is_event else scope,
                    issuer_warp=execution_issuer_warp(op)))
                if lock.type.is_event:
                    effects.extend(_memory_effect("W", lock, issuer, issuer_warp=execution_issuer_warp(op)))
        for block in op.blocks:
            for body_op in block.ops:
                body_effects = memory_effects(body_op)
                if body_effects is None:
                    return None
                effects.extend(body_effects)
        return effects
    return None


def has_ordering_effect(op: Op) -> bool:
    """Whether ``op`` or a nested operation constrains operation ordering."""
    if isinstance(op, (BarrierOp, PersistentPipelineOp)) or isinstance(op, AsyncOp) and op.attrs.get("release_prior"):
        return True
    if isinstance(op, OperandPipelineOp) and releases_cluster_banks(op):
        # Hardware cluster bank release drains every bank and rendezvouses at
        # this completed-region boundary (LowerRolledK; modeled the same way
        # by sync analysis). Other regions keep their effect-based ordering.
        return True
    return any(
        has_ordering_effect(nested) for block in op.blocks for nested in block.ops
    )


def releases_cluster_banks(op: Op) -> bool:
    """Whether hardware cluster bank release completes an MMA issue in ``op``.

    PipelineClusterBanks gives every MMA event of its kernel CTA release masks.
    """
    return any("completion_cta_masks" in issue.lock.type.attrs for issue in find_ops_of_type(op, AsyncOp))


def ordered_async_roots(op: Op) -> set[Value]:
    """Accumulator roots ordered by an MMA engine, without a completion wait.

    This permits overlapping issues, not access by another engine or reuse of
    their source buffers. An await still completes all effects of its own lock.
    """
    if not isinstance(op, AsyncOp) or not cast(LockType, op.lock.type).orders_async_writes:
        return set()
    if not op.body.ops or not all(isinstance(inner, MatmulOp) for inner in op.body.ops):
        return set()
    return {
        root
        for inner in op.body.ops
        if isinstance(inner, MatmulOp)
        if (root := root_buffer(inner.dst)) is not None
    }


def _lock_scope(lock: Value) -> CollectiveScope | None:
    """The scope at which a lock's initialization must be visible, if any."""
    assert isinstance(lock.type, LockType)
    if lock_is_cluster_scoped(lock):
        return CollectiveScope.CLUSTER
    return CollectiveScope.BLOCK if lock.type.is_event else None


def lock_is_cluster_scoped(lock: Value) -> bool:
    """Whether a lock is initialized, issued or completed across the cluster."""
    typ = cast(LockType, lock.type)
    return (typ.kind == "cluster_mbar" or typ.cta_group == 2
            or "completion_cta_masks" in typ.attrs or lock_has_tma_multicast(lock))


def lock_has_tma_multicast(lock: Value) -> bool:
    """Whether this specific lock coordinates a multicast TMA async group."""
    return any(
        isinstance(user, AsyncOp) and user.is_tma_multicast for user in lock.users()
    )


def is_side_effect_free(op: Op) -> bool:
    """Safe to move, and interchangeable with an identical op.

    Same operands and attrs always produce the same result, and nothing is read
    or written along the way.
    """
    if isinstance(op, PTXTemplateOp):
        return op.attrs.get("pure") is True
    if isinstance(op, AllocOp) and isinstance(op.result().type, TmemTensorType):
        return False
    return isinstance(
        op,
        (
            AllocOp,
            BlockIdOp,
            ClusterBlockIdsOp,
            IndexAddOp,
            IndexConstantOp,
            IndexDivOp,
            IndexLtOp,
            IndexModOp,
            IndexMulOp,
            PredicateOp,
            PtrAddOp,
            ConstantOp,
            SelectOp,
            LockViewOp,
            ReinterpretOp,
            ReshapeOp,
            ThreadIdOp,
            TileOp,
            ToPtrOp,
            WarpGroupIdOp,
            WarpIdsOp,
        ),
    )


def is_elementwise(op: Op) -> bool:
    """Applies one scalar function to each element, independently.

    Element i of the result depends on element i of the input and nothing else,
    so the op carries no cross-element dependency: it can be split along any
    axis, fused with another of its kind, or applied to a tile in place.
    """
    return isinstance(op, ElementwiseOp)


def effective_operands(op: Op) -> list[Value]:
    """An op's explicit operands plus the values its blocks capture.

    A block-bearing op (e.g. ``async``, ``for``) references SSA values defined
    in the enclosing scope from inside its body. Those captures are real data
    dependencies but are not in ``op.operands`` (the body refers to them
    directly). This returns ``op.operands`` followed by each captured value —
    used somewhere in the blocks, defined outside them — so dependency/SSA
    analysis sees an op's full read-set whether a value is an explicit operand
    or a block capture. For an op with no blocks it is just ``op.operands``.

    Single program-order walk leaning on SSA: a value used before it is defined
    within ``op`` must come from the enclosing scope, so it is a capture. For
    each op we record any operands not yet defined, recurse into its blocks
    (whose arguments — and, in SSA order, earlier siblings' results — are
    already defined), then mark its results defined for later siblings.
    """
    defined: set[Value] = set()
    effective: list[Value] = []
    effective_set: set[Value] = set()

    def visit(o: Op) -> None:
        for v in o.operands:
            if v not in defined and v not in effective_set:
                effective_set.add(v)
                effective.append(v)
        for block in o.blocks:
            defined.update(block.arguments)
            for inner in block.ops:
                visit(inner)
        defined.update(o.results)

    visit(op)
    return effective


@gpu_dialect.register_op("warp_ids")
class WarpIdsOp(GpuOp):
    """Produce the 3D warp index within the block."""

    @classmethod
    def build(cls) -> "WarpIdsOp":
        idx = IndexType()
        return cls(
            operands=[],
            results=[Value(name=name, type=idx) for name in ["wx", "wy", "wz"]],
        )

    @property
    def x(self) -> Value:
        return self.results[0]

    @property
    def y(self) -> Value:
        return self.results[1]

    @property
    def z(self) -> Value:
        return self.results[2]
