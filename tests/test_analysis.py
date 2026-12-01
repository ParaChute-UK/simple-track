import matplotlib.pyplot as plt
import numpy as np

import simpletrack.analysis as st_analysis


def test_plot_lifetime_phase_space_returns_correct_data(mwe_timeline):
    fig, ax = st_analysis.plot_lifetime_phase_space(mwe_timeline)

    # Check that the figure and axes are created
    assert isinstance(fig, plt.Figure)
    assert isinstance(ax, plt.Axes)


def test_get_feature_aggregate_lifetime_phase_space_data_mean_no_lifetime_window(
    mwe_timeline,
):
    # Test without lifetime window
    result = st_analysis._get_feature_aggregate_lifetime_phase_space_data(
        mwe_timeline, "mean"
    )

    expected_x = np.array([1000 / 3, 400, 400, 200, 500, 500])
    expected_y = np.array([1 + 1 / 3, 1, 1, 1, 1, 1])
    assert isinstance(result, dict)
    assert np.allclose(result["mean"]["x"], expected_x)
    assert np.allclose(result["mean"]["y"], expected_y)


def test_get_feature_aggregate_lifetime_phase_spsace_data_multiple_aggs_no_lifetime_window(
    mwe_timeline,
):
    # Test with multiple aggregates and no lifetime window
    result = st_analysis._get_feature_aggregate_lifetime_phase_space_data(
        mwe_timeline, ["mean", "max"]
    )

    assert isinstance(result, dict)
    assert isinstance(result.get("mean"), dict)
    assert isinstance(result.get("max"), dict)


def test_get_feature_aggregate_lifetime_phase_space_data_invalid_aggregate_func(
    mwe_timeline,
):
    # Test with an invalid aggregate function
    try:
        st_analysis._get_feature_aggregate_lifetime_phase_space_data(
            mwe_timeline, "invalid_aggregate"
        )
    except ValueError as e:
        pass


def test_get_feature_aggregate_lifetime_phase_space_data_50th_percentile(
    mwe_timeline,
):
    # Test with a valid percentile aggregate function
    result = st_analysis._get_feature_aggregate_lifetime_phase_space_data(
        mwe_timeline, "50th_percentile"
    )

    expected_x = np.array([400, 400, 400, 200, 500, 500])
    expected_y = np.array([1, 1, 1, 1, 1, 1])
    assert np.allclose(result["50th_percentile"]["x"], expected_x)
    assert np.allclose(result["50th_percentile"]["y"], expected_y)


def test_get_feature_aggregate_lifetime_phase_space_data_with_lifetime_window(
    mwe_timeline,
):
    # Test with a lifetime window
    result = st_analysis._get_feature_aggregate_lifetime_phase_space_data(
        mwe_timeline, "mean", lifetime_window=3
    )

    print(result)

    expected_x = np.array([1000 / 3, 400, 400])
    expected_y = np.array([1 + 1 / 3, 1, 1])
    assert isinstance(result, dict)
    assert np.allclose(result["mean"]["x"], expected_x)
    assert np.allclose(result["mean"]["y"], expected_y)


def test_get_feature_data_by_lifetime_single_property(mwe_timeline):
    # Test the get_feature_data_by_lifetime function
    result = st_analysis._get_feature_data_by_lifetime(mwe_timeline, "get_size")
    expected = {1: [400, 400, 400], 2: [400, 400, 400, 200, 500, 500], 3: [200]}
    assert isinstance(result, dict)
    assert result["get_size"] == expected


def test_get_feature_data_by_lifetime_multiple_properties(mwe_timeline):
    # Test the get_feature_data_by_lifetime function with multiple properties
    result = st_analysis._get_feature_data_by_lifetime(
        mwe_timeline, ["get_size", "max"]
    )
    expected_size = {1: [400, 400, 400], 2: [400, 400, 400, 200, 500, 500], 3: [200]}
    expected_max = {1: [2, 1, 1], 2: [1, 1, 1, 1, 1, 1], 3: [1]}
    assert isinstance(result, dict)
    assert result["get_size"] == expected_size
    assert result["max"] == expected_max


def test_get_single_feature_lifetime_phase_space_data(mwe_timeline):
    # Test the get_single_feature_lifetime_phase_space_data function
    result = st_analysis._get_single_feature_lifetime_phase_space_data(mwe_timeline, 1)
    expected_x = np.array([400, 400, 400])
    expected_y = np.array([2, 1, 1])
    assert isinstance(result, dict)
    assert np.allclose(result["x"], expected_x)
    assert np.allclose(result["y"], expected_y)


def test_get_single_feature_lifetime_phase_space_data_lifetime_window(mwe_timeline):
    # Test the get_single_feature_lifetime_phase_space_data function
    result = st_analysis._get_single_feature_lifetime_phase_space_data(
        mwe_timeline, 1, lifetime_window=2
    )
    expected_x = np.array([400, 400])
    expected_y = np.array([2, 1])
    assert isinstance(result, dict)
    assert np.allclose(result["x"], expected_x)
    assert np.allclose(result["y"], expected_y)
