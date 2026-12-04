"""Output traversal in units of complete logical CTA clusters."""

POCKET_ORDERS = ("m", "n", "m_serpentine", "n_serpentine", "m_inner_serpentine", "n_inner_serpentine")

def validate_pocket(pocket):
    if pocket is not None and (
        not isinstance(pocket, (tuple, list))
        or len(pocket) != 2
        or any(type(d) is not int or d < 1 for d in pocket)
    ):
        raise ValueError("output_grid_pocket must contain two positive integers")

def pocket_candidates(rows, columns):
    """Distinct square and rectangular choices for a cluster output grid.

    Keep the existing raster order as the incumbent when measuring these.
    Skinny grids cannot improve reuse of both operands with pockets.
    """
    if min(rows, columns) < 2:
        return []
    return list(dict.fromkeys(
        (min(pm, rows), min(pn, columns))
        for pm, pn in ((2, 2), (4, 4), (8, 8), (2, 8), (8, 2))
    ))

def pocket_coordinates(index, rows, columns, pocket, fast_axis="m", order="m"):
    """Reference permutation, with compact final pockets and no added work."""
    validate_pocket(pocket)
    if not 0 <= index < rows * columns or fast_axis not in ("m", "n"):
        raise ValueError("invalid output work index or fast axis")
    if order not in POCKET_ORDERS:
        raise ValueError("invalid pocket traversal order")
    if order.startswith("n"):
        swapped = "n" if fast_axis == "m" else "m"
        n, m = pocket_coordinates(index, columns, rows, pocket[::-1], swapped, "m" + order[1:])
        return m, n
    pm, pn = min(pocket[0], rows), min(pocket[1], columns)
    band = index // (pm * columns)
    m0 = band * pm
    height = min(pm, rows - m0)
    within = index % (pm * columns)
    n0 = within // (height * pn) * pn
    width = min(pn, columns - n0)
    inside = within % (height * pn)
    if fast_axis == "m":
        col, row = divmod(inside, height)
        if order == "m_inner_serpentine" and col % 2:
            row = height - 1 - row
    else:
        row, col = divmod(inside, width)
        if order == "m_inner_serpentine" and row % 2:
            col = width - 1 - col
    m, n = m0 + row, n0 + col
    return m, columns - 1 - n if order == "m_serpentine" and band % 2 else n

def pocket_index_coordinates(index, rows, columns, pocket, ops, fast_axis="m", order="m"):
    """Build the reference permutation using SSA index arithmetic.

    Divisible grids use only constant divisors. Ragged pocket extents use
    small pure register templates; all operand addressing remains in IR.
    """
    from .cluster_layout import index_expr
    from .gpu_dialect import (
        IndexAddOp, IndexConstantOp, IndexDivOp, IndexModOp, IndexMulOp, IndexType, PTXTemplateOp,
    )

    if order.startswith("n"):
        swapped = "n" if fast_axis == "m" else "m"
        n, m = pocket_index_coordinates(index, columns, rows, pocket[::-1], ops, swapped, "m" + order[1:])
        return m, n

    def expr(cls, a, b):
        return index_expr(ops, cls, a, b)

    def tail_extent(total, start, limit):
        if total % limit == 0:
            return limit
        op = PTXTemplateOp.build(
            [start], [IndexType()],
            f"sub.u32 ${{b32:remaining}}, {total}, ${{b32:operand.start.val}};\n"
            f"min.u32 ${{b32:result.extent.val}}, ${{b32:remaining}}, {limit};\n",
            operand_names=["start"], result_names=["extent"],
            attrs={"pure": True, "uniform_index": True},
        )
        ops.append(op)
        return op.result()

    def serpentine(outer, inner, extent):
        if isinstance(extent, int):
            constant = IndexConstantOp.build(extent)
            ops.append(constant)
            extent = constant.result()
        reverse = PTXTemplateOp.build(
            [outer, inner, extent], [IndexType()],
            "and.b32 ${b32:odd}, ${b32:operand.outer.val}, 1;\n"
            "setp.ne.u32 ${pred:reverse}, ${b32:odd}, 0;\n"
            "sub.u32 ${b32:last}, ${b32:operand.extent.val}, 1;\n"
            "sub.u32 ${b32:reversed}, ${b32:last}, ${b32:operand.inner.val};\n"
            "selp.u32 ${b32:result.index.val}, ${b32:reversed}, "
            "${b32:operand.inner.val}, ${pred:reverse};\n",
            operand_names=["outer", "inner", "extent"], result_names=["index"],
            attrs={"pure": True, "uniform_index": True},
        )
        ops.append(reverse)
        return reverse.result()

    pm, pn = min(pocket[0], rows), min(pocket[1], columns)
    band = expr(IndexDivOp, index, pm * columns)
    m0 = expr(IndexMulOp, band, pm)
    height = tail_extent(rows, m0, pm)
    within = expr(IndexModOp, index, pm * columns)
    span = height * pn if isinstance(height, int) else expr(IndexMulOp, height, pn)
    n0 = expr(IndexMulOp, expr(IndexDivOp, within, span), pn)
    width = tail_extent(columns, n0, pn)
    inside = expr(IndexModOp, within, span)
    if order == "m_inner_serpentine" and pm > 1 and pn > 1:
        if fast_axis == "m":
            row = expr(IndexModOp, inside, height)
            col = expr(IndexDivOp, inside, height)
            row = serpentine(col, row, height)
        else:
            row = expr(IndexDivOp, inside, width)
            col = expr(IndexModOp, inside, width)
            col = serpentine(row, col, width)
        m, n = expr(IndexAddOp, m0, row), expr(IndexAddOp, n0, col)
    elif fast_axis == "m":
        m = expr(IndexAddOp, m0, expr(IndexModOp, inside, height))
        n = expr(IndexAddOp, n0, expr(IndexDivOp, inside, height))
    else:
        m = expr(IndexAddOp, m0, expr(IndexDivOp, inside, width))
        n = expr(IndexAddOp, n0, expr(IndexModOp, inside, width))
    if order == "m_serpentine" and rows > pm and columns > 1:
        reverse = PTXTemplateOp.build(
            [band, n], [IndexType()],
            "and.b32 ${b32:odd}, ${b32:operand.band.val}, 1;\n"
            "setp.ne.u32 ${pred:reverse}, ${b32:odd}, 0;\n"
            f"sub.u32 ${{b32:reversed}}, {columns - 1}, ${{b32:operand.column.val}};\n"
            "selp.u32 ${b32:result.column.val}, ${b32:reversed}, ${b32:operand.column.val}, ${pred:reverse};\n",
            operand_names=["band", "column"], result_names=["column"],
            attrs={"pure": True, "uniform_index": True},
        )
        ops.append(reverse)
        n = reverse.result()
    return m, n
