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


def test_assign_features_to_bins(mwe_timeline):
    binned_features = st_analysis._assign_features_to_bins(
        mwe_timeline, "get_size", bins=[0, 100, 300, 500, 1000]
    )

    # For convenience, just test the lengths of the binned features
    assert len(binned_features[(0, 100)]) == 0
    assert len(binned_features[(100, 300)]) == 2
    assert len(binned_features[(300, 500)]) == 5
    assert len(binned_features[(500, 1000)]) == 2


def test_assign_feature_to_bins_lifetime(mwe_timeline):
    binned_features = st_analysis._assign_features_to_bins(
        mwe_timeline, "lifetime", bins=[1, 2, 4, 8]
    )
    print(binned_features)

    # For convenience, just test the lengths of the binned features
    assert (
        len(binned_features[(1, 2)]) == 1
    )  # Skipped first frame, so only feautre 2 counts here (3 inherits lifetime from 2)
    assert len(binned_features[(2, 4)]) == 4
    assert len(binned_features[(4, 8)]) == 4  # F3 inherits lifetime of 4 from F2


def get_mwe_size_distribution_data():
    """
    Return the expected distribution of interactions for the MWE timeline binned by size
    """
    expected_first_bin = {
        "persisting": 0,
        "growing": 0,
        "new": 0,
        "accreting": 0,
        "shrinking": 0,
        "dissipating": 0,
        "splitting_from": 0,
        "fragmenting": 0,
    }

    expected_second_bin = {
        "persisting": 0,
        "growing": 0,
        "new": 0,
        "accreting": 0,
        "shrinking": 0,
        "dissipating": 0,
        "splitting_from": 1,  # For the two smaller fragments that split from the larger feature
        "fragmenting": 1,
    }

    expected_third_bin = {
        "persisting": 3,
        "growing": 0,
        "new": 1,
        "accreting": 0,
        "shrinking": 0,
        "dissipating": 1,
        "splitting_from": 0,
        "fragmenting": 0,
    }

    expected_fourth_bin = {
        "persisting": 0,
        "growing": 0,
        "new": 0,
        "accreting": 1,
        "shrinking": 0,
        "dissipating": 1,
        "splitting_from": 0,
        "fragmenting": 0,
    }

    return {
        (0, 100): expected_first_bin,
        (100, 300): expected_second_bin,
        (300, 500): expected_third_bin,
        (500, 1000): expected_fourth_bin,
    }


def test_populate_feature_assignment_counts(mwe_timeline):
    binned_features = st_analysis._assign_features_to_bins(
        mwe_timeline, "get_size", bins=[0, 100, 300, 500, 1000]
    )
    feature_counts = st_analysis._populate_feature_assignment_counts(
        binned_features, "get_size"
    )
    expected_distribution_data = get_mwe_size_distribution_data()
    assert feature_counts == expected_distribution_data


def test_get_feature_distribution_data(mwe_timeline):
    # Test the get_feature_distribution_data function
    result = st_analysis.get_feature_distribution_data(
        mwe_timeline, "get_size", bins=[0, 100, 300, 500, 1000]
    )
    expected_distribution_data = get_mwe_size_distribution_data()
    assert result == expected_distribution_data
