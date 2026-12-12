from semantic_vault.subshot import _merge_close, _split_times


def test_split_times_accumulates_flux():
    # 每段累计超过 10 就切一刀
    fluxes = [4, 3, 5, 1, 9, 2, 8]
    # 4+3+5=12 在 i=2 切; 1+9=10 在 i=4 切; 2+8=10 在 i=6 切
    assert _split_times(fluxes, 10.0) == [2, 4, 6]


def test_split_times_no_cut_when_below_threshold():
    assert _split_times([1, 2, 3], 10.0) == []


def test_split_times_resets_after_cut():
    # 超阈值切一刀后重新累加, 不会把切点前的累计带过来
    fluxes = [10, 10, 10]
    assert _split_times(fluxes, 10.0) == [0, 1, 2]


def test_merge_close_keeps_endpoints():
    bounds = [0.0, 2.0, 5.0, 20.0]
    # 2.0 离 0.0 不足 8s 被并掉; 5.0 也不足 8s 被并掉; 20.0(终点) 保留
    assert _merge_close(bounds, 8.0) == [0.0, 20.0]


def test_merge_close_respects_gap():
    bounds = [0.0, 10.0, 11.0, 30.0]
    # 10.0 保留; 11.0 离 10.0 不足 8s 被并掉; 30.0(终点) 保留
    assert _merge_close(bounds, 8.0) == [0.0, 10.0, 30.0]


def test_merge_close_short_list():
    assert _merge_close([0.0, 5.0], 8.0) == [0.0, 5.0]
