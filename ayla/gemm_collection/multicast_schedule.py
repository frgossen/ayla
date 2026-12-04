"""Preserve native MMA pairing when narrowing launch-bound multicast."""

def narrower_multicast_schedule(config):
    """Return a launch-bound two-CTA alternative that preserves native MMA pairing."""
    group = config.get("cta_group", 1)
    cm = config.get("cluster_m_ctas") or group
    cn = config.get("cluster_n_ctas", 1)
    if (cm * cn not in (4, 8) or config.get("output_grid_size") is not None
            or config.get("batch_grid_size") is not None
            or not config.get("multicast_operands", True)
            or any("multicast" in name for tensor in (config.get("operand_move_attrs") or {}).values()
                   for name in tensor)):
        return None
    if group == 1 and min(cm, cn) != 1:
        return None
    pair = {**config, "cluster_m_ctas": group if group == 2 else min(cm, 2),
            "cluster_n_ctas": 1 if group == 2 else min(cn, 2), "cluster_dim": None}
    if (cm == group == 2 and tuple(config.get("cluster_dim") or ()) == (cm * cn, 1, 1)
            and config.get("output_grid_pocket") is None
            and config.get("mma_m_tile") is None
            and config.get("output_m_tiles_per_cta", 1) == config.get("output_n_tiles_per_cta", 1) == 1):
        # A flat wide cluster visits its neighboring N tiles before advancing
        # M. Keep that order after replacing each cluster with several pairs.
        pair["output_grid_pocket"] = (1, cn)
    return pair

def prepare_blackwell_multicast(build, config):
    """Compile the selected native GEMM and replace it when fewer waves suffice."""
    from ..gemm_schedule_waves import choose_multicast_launcher

    wide = build(config)
    narrow_config = narrower_multicast_schedule(config)
    if narrow_config is None:
        return wide, config
    selected = choose_multicast_launcher(wide, lambda: build(narrow_config))
    return (wide, config) if selected is wide else (selected, narrow_config)
