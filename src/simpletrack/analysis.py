import matplotlib.pyplot as plt
import numpy as np

from simpletrack.frame import Frame, Timeline

DEFAULT_COLOURS = [
    "#FF1F5B",
    "#00CD6C",
    "#009ADE",
    "#AF58BA",
    "#FFC61E",
    "#F28522",
    "#A0B1BA",
    "#A6761D",
]


def plot_lifetime_phase_space(
    timeline: Timeline,
    feature_id: int | list = None,
    feature_aggregate: str | list = None,
    lifetime_window: int = None,
    x_property: str = "get_size",
    y_property: str = "max",
    colours: list[str] = None,
    axis: plt.Axes | None = None,
) -> list[plt.Figure, plt.Axes]:
    """
    Plot the lifetime phase space of a given feature or aggregate of features.

    Parameters
    ----------
    timeline : Timeline
        The timeline object containing the tracked features.
    feature_id : int or list, optional
        The ID(s) of the feature(s) to plot. If None, no features are plotted.
    feature_aggregate : str or list, optional
        The aggregate(s) of features to plot.
        Supported aggregates are "mean", "min", "max", "sum" or "xth percentile"
        (e.g., "90th percentile").
        If a list is provided, multiple aggregates will be plotted.
        If None, no aggregates are plotted.
    lifetime_window : int, optional
        The lifetime window to consider for the plot.
        If None, all lifetimes are considered.
    x_property : str, optional
        The property to plot on the x-axis. Default is "size".
    y_property : str, optional
        The property to plot on the y-axis. Default is "max".
    axis : matplotlib.axes.Axes, optional
        The axis to plot on. If None, a new figure and axis are created.

    Returns
    -------
    matplotlib.figure.Figure,
        The figure containing the plot.
    matplotlib.axes.Axes
        The axis containing the plot.
    """
    if axis is None:
        fig, axis = plt.subplots()
    else:
        fig = plt.gcf()

    # Get the list of features to plot and their first appearance in the timeline
    features_to_plot = []
    if feature_id is not None:
        if isinstance(feature_id, int):
            feature_id = [feature_id]
        for fid in feature_id:
            appearance_time = timeline.get_appearance_time_of_feature(fid)
            if appearance_time is None:
                print(f"Feature ID {fid} not found in the timeline.")
            else:
                features_to_plot.append(fid)

    # Build the lifetime phase space data for the specified features
    lifetime_phase_space_data = {}
    for fid in features_to_plot:
        # Add data to the lifetime phase space dictionary
        feature_data = _get_single_feature_lifetime_phase_space_data(
            timeline, fid, lifetime_window, x_property, y_property
        )
        lifetime_phase_space_data[f"Feature {fid}"] = feature_data

    # Add feature aggregates to the lifetime phase space data
    if feature_aggregate is not None:
        aggregate_data = _get_feature_aggregate_lifetime_phase_space_data(
            timeline, feature_aggregate, lifetime_window, x_property, y_property
        )
        lifetime_phase_space_data.update(aggregate_data)

    # Define colours
    if colours is None:
        colours = DEFAULT_COLOURS
    if colours is not None and len(colours) < len(lifetime_phase_space_data):
        colours = colours * (len(lifetime_phase_space_data) // len(colours) + 1)
    if isinstance(colours, str):
        colours = [colours] * len(lifetime_phase_space_data)

    # Plot the lifetime phase space data
    for (label, data), color in zip(
        lifetime_phase_space_data.items(), colours, strict=False
    ):
        _make_phase_space_plot(
            data,
            label,
            axis,
            color,
        )

    # Add axis labels and legend
    axis.legend()
    axis.set_xlabel(x_property)
    axis.set_ylabel(y_property)

    return fig, axis


def plot_feature_distributions(
    timeline: list[Timeline],
    feature_property: str,
    bins: np.ndarray,
    normalise: bool = True,
    skip_first_frame: bool = True,
    axis: plt.Axes = None,
    labels: list[str] = None,
) -> tuple:
    """
    Plots the feature distributions for a given timeline or timelines,
    binned by a specified feature property.

    Parameters:
        timeline (Timeline):
            The timeline containing the features.
        property (str):
            The property of the features to be binned.
        bins (np.ndarray):
            The bin edges for the histogram.
        normalise (bool):
            Whether to normalise the counts by total counts per bin.
            Defaults to True.
        skip_first_frame (bool):
            Whether to skip the first frame in the timeline.
            Defaults to True.
        axis (matplotlib.axes.Axes):
            An optional matplotlib Axes object to plot on.
            If None, a new figure and axes will be created.
        labels (list[str], optional):
            Labels for each timeline, used for grouping/legend purposes when
            multiple timelines are provided.
            If None, defaults to "Timeline 1", "Timeline 2", etc.


    Returns:
    tuple:
        A tuple containing the matplotlib figure, axes, and the
        feature assignment counts dictionary.
    """

    if isinstance(timeline, Timeline):
        timeline = [timeline]  # Convert to list for uniform processing

    if labels is None:
        labels = [f"Timeline {i + 1}" for i in range(len(timeline))]

    all_feature_assignment_counts = {}
    for tl, label in zip(timeline, labels, strict=True):
        feature_assignment_counts = get_feature_distribution_data(
            tl,
            feature_property,
            bins,
            skip_first_frame,
        )
        all_feature_assignment_counts[label] = feature_assignment_counts

    # Define colours
    cols_idxs = [1, 2, 3, 4]
    cols = [DEFAULT_COLOURS[i] for i in cols_idxs]
    categories_and_cols = {
        "persisting": "white",
        "growing": cols[0],
        "new": adjust_lightness(cols[0], 1.5),
        "accreting": cols[3],
        "shrinking": cols[2],
        "dissipating": adjust_lightness(cols[2], 1.5),
        "splitting_from": cols[1],
        "fragmenting": adjust_lightness(cols[1], 1.5),
    }

    categories = list(categories_and_cols.keys())

    if axis is None:
        fig, axis = plt.subplots(figsize=(12, 6))
    else:
        fig = plt.gcf()

    # Set bar width properties
    n_groups = len(all_feature_assignment_counts)
    bar_width = 0.8 / n_groups

    # Set bin labels
    if n_groups == 1:
        bin_labels = [
            f"{b[0]}–{b[1]}\n(n={sum(counts.values())})"
            for b, counts in feature_assignment_counts.items()
        ]
    else:
        bin_labels = [f"{b[0]}–{b[1]}" for b in feature_assignment_counts]

    # Loop over each timeline and plot the bars for each category
    for tl_idx, (label, feature_assignment_counts) in enumerate(
        all_feature_assignment_counts.items()
    ):
        # Extract data matrix (bins x categories)
        data = np.array(
            [
                [counts[cat] for cat in categories]
                for counts in feature_assignment_counts.values()
            ],
            dtype=float,
        )

        if normalise:
            totals = data.sum(axis=1, keepdims=True)
            totals[totals == 0] = 1  # Avoid division by zero
            data = data / totals
        else:
            axis.semilogy()  # Set y-axis to logarithmic scale if not normalizing

        # Keep track of the bottom of the bars for stacking
        bottom = np.zeros(len(bin_labels))
        # Calulate width offset
        offset = (tl_idx - (n_groups - 1) / 2) * bar_width

        for i, cat in enumerate(categories):
            values = data[:, i]
            edgecolor = "black" if cat == "persisting" else None
            x = np.arange(len(bin_labels))

            axis.bar(
                x + offset,
                values,
                bar_width,
                bottom=bottom,
                label=cat.capitalize().replace("_", " ") if tl_idx == 0 else None,
                color=categories_and_cols[cat],
                edgecolor=edgecolor,
            )
            bottom += values

    axis.set_xticks(x)
    axis.set_xticklabels(bin_labels)
    axis.set_xlabel(f"{feature_property} Bin")
    axis.set_ylabel("Proportion" if normalise else "Count")
    axis.set_title(
        f"Feature Distribution by {feature_property}"
        + (" (Normalised)" if normalise else "")
    )
    axis.tick_params(axis="x", rotation=45)

    timeline_text = "Input Timelines:\n" + "\n".join(f"• {label}" for label in labels)
    timeline_text += "\n\nCategories:"
    axis.legend(
        title=timeline_text,
        bbox_to_anchor=(1.02, 0.5),
        loc="center left",
    )
    plt.show()
    plt.tight_layout()

    return fig, axis, all_feature_assignment_counts


def _make_phase_space_plot(
    data_dict: dict,
    label: str,
    axis: plt.Axes,
    color: str,
):
    x_data = data_dict["x"]
    y_data = data_dict["y"]
    x_err_data = data_dict.get("xerr")
    y_err_data = data_dict.get("yerr")
    line, bars, caps = axis.errorbar(
        x_data,
        y_data,
        xerr=x_err_data,
        yerr=y_err_data,
        # ecolor=marker_colors[-1],
        marker="o",
        # mfc=marker_colors[-1],
        mec="k",
        mew=1.0,
        label=label.capitalize(),
        ls="-",
        color=color,
        # c=marker_colors[-1]
    )

    # Changes the marker of every fifth point to a square for better visibility
    fifth_indices = np.arange(4, len(x_data), 5)
    axis.plot(
        np.asarray(x_data)[fifth_indices],
        np.asarray(y_data)[fifth_indices],
        linestyle="None",
        marker="s",
        color=color,
        # markerfacecolor=marker_colors[-1],
        markeredgecolor="k",
        markeredgewidth=1.0,
        label="_nolegend_",
        zorder=10,
        ms=7,
    )

    # Add arrows between points to indicate direction of increasing lifetime
    for i in range(len(x_data) - 1):
        axis.annotate(
            "",
            xy=(x_data[i + 1], y_data[i + 1]),
            xytext=(x_data[i], y_data[i]),
            arrowprops=dict(arrowstyle="->", color=color, lw=1.0, alpha=0.7),
            zorder=5,
        )

    [bar.set_alpha(0.1) for bar in bars]
    [cap.set_alpha(0.2) for cap in caps]


def _get_feature_aggregate_lifetime_phase_space_data(
    timeline: Timeline,
    feature_aggregate: str | list,
    lifetime_window: int = None,
    x_property: str = "get_size",
    y_property: str = "max",
) -> dict:
    """
    Get the lifetime phase space data for a given aggregate of features.

    Parameters
    ----------
    timeline : Timeline
        The timeline object containing the tracked features.
    feature_aggregate : str or list
        The aggregate(s) of features to get the lifetime phase space for.
        Supported aggregates are "mean", "min", "max", "sum" or "xth percentile"
        (e.g., "90th percentile").
        If a list is provided, multiple aggregates will be returned.
    lifetime_window : int, optional
        The lifetime window to consider for the data. If None, all lifetimes are
        considered.
    x_property : str, optional
        The property to use for the x-axis. Default is "size".
    y_property : str, optional
        The property to use for the y-axis. Default is "max".

    Returns
    -------
    dict
        A dictionary containing the x and y values for the specified feature's
        lifetime phase space.
        Example: {"x": [...], "y": [...]}
    """
    aggregate_map = {
        "mean": np.nanmean,
        "min": np.nanmin,
        "max": np.nanmax,
        "sum": np.nansum,
        "percentile": None,  # defined below,
    }

    if isinstance(feature_aggregate, str):
        feature_aggregate = [feature_aggregate]

    aggregate_data = {}
    for aggregate in feature_aggregate:
        # Construct percentile aggregate function
        if "percentile" in aggregate or "Percentile" in aggregate:
            percentile_value = "".join(x for x in aggregate if x.isdigit())
            percentile_value = int(percentile_value) if percentile_value else 50

            def aggregate_func(x, percentile_value=percentile_value, axis=1):
                return np.nanpercentile(x, percentile_value, axis=axis)
        else:
            aggregate_func = aggregate_map.get(aggregate)

        if aggregate_func is None:
            raise ValueError(
                f"Unsupported feature aggregate: {aggregate}. "
                f"Supported aggregates are: {list(aggregate_map.keys())}."
            )

        # Get the lifetime phase space data for the specified aggregate
        feature_data = _get_feature_data_by_lifetime(
            timeline, property=[x_property, y_property]
        )
        x_values = feature_data[x_property]
        y_values = feature_data[y_property]

        # Unpack these dictionaries into lists of values for aggregation
        # Also apply lifetime window if specified
        x_values = [sublist[:lifetime_window] for sublist in x_values.values()]
        y_values = [sublist[:lifetime_window] for sublist in y_values.values()]

        # Pad list to ensure all sublists are the same length for aggregation
        max_length = max(len(sublist) for sublist in x_values)
        x_values = [
            np.pad(
                np.array(sublist, dtype=float),
                pad_width=(0, max_length - len(sublist)),
                mode="constant",
                constant_values=np.nan,
            )
            for sublist in x_values
        ]
        y_values = [
            np.pad(
                np.array(sublist, dtype=float),
                pad_width=(0, max_length - len(sublist)),
                mode="constant",
                constant_values=np.nan,
            )
            for sublist in y_values
        ]

        # Apply the aggregate function to the x and y values
        aggregated_x = aggregate_func(x_values, axis=0)
        aggregated_y = aggregate_func(y_values, axis=0)

        # Store the aggregated data in the dictionary
        aggregate_data[aggregate] = {"x": aggregated_x, "y": aggregated_y}

    return aggregate_data


def _get_feature_data_by_lifetime(
    timeline: Timeline,
    property: str | list = "get_size",
) -> dict:
    """
    Get the requested feature data compiled by lifetime for all features
    in the timeline. Returns a dict where each key is a feature ID
    and the values are lists of the requested property.

    If multiple properties are requested, a nested dict is returned
    where the first level keys are property names and the second level keys
    are feature IDs.
    """
    if isinstance(property, str):
        property = [property]

    # Construct nested dict of property -> feature_id (-> list of values later)
    features_data = {prop: {} for prop in property}

    for frame in timeline.get_timeline().values():
        for feature in frame.features.values():
            fid = feature.id

            for prop in property:
                if fid not in features_data[prop]:
                    features_data[prop][fid] = []

            # Get the requested property value
            for prop in property:
                prop_value = getattr(feature, prop)
                if callable(prop_value):
                    prop_value = prop_value()

                features_data[prop][fid].append(prop_value)

    return features_data


def _get_single_feature_lifetime_phase_space_data(
    timeline: Timeline,
    feature_id: int,
    lifetime_window: int = None,
    x_property: str = "get_size",
    y_property: str = "max",
) -> dict:
    """
    Get the lifetime phase space data for a single feature.

    Parameters
    ----------
    timeline : Timeline
        The timeline object containing the tracked features.
    feature_id : int
        The ID of the feature to get the lifetime phase space for.
    lifetime_window : int, optional
        The lifetime window to consider for the data. If None, all lifetimes are
        considered.
    x_property : str, optional
        The property to use for the x-axis. Default is "size".
    y_property : str, optional
        The property to use for the y-axis. Default is "max".

    Returns
    -------
    dict
        A dictionary containing the x and y values for the specified feature's
        lifetime phase space.
        Example: {"x": [...], "y": [...]}
    """
    frame_times = list(timeline.get_timeline().keys())
    appearance_time = timeline.get_appearance_time_of_feature(feature_id)

    feature_data = {"x": [], "y": []}

    # Get the times to iterate over based on lifetime_window
    start_idx = frame_times.index(appearance_time)
    if lifetime_window is not None:
        end_idx = min(start_idx + lifetime_window, len(frame_times))
    else:
        end_idx = len(frame_times)

    # Iterate over the relevant frame times and collect the x and y properties
    for time in frame_times[start_idx:end_idx]:
        frame = timeline.get_frame(time)
        feature = frame.get_feature(feature_id)
        if feature is not None:
            x_value = getattr(feature, x_property)
            y_value = getattr(feature, y_property)
            if callable(x_value):
                x_value = x_value()
            if callable(y_value):
                y_value = y_value()
            feature_data["x"].append(x_value)
            feature_data["y"].append(y_value)

    return feature_data


def _assign_features_to_bins(
    timeline: Timeline,
    feature_property: str,
    bins: np.ndarray,
    skip_first_frame: bool = True,
) -> dict:
    """
    Looks through every feature in the timeline, assigns it to a bin
    based on the specified property.

    Also, find the same feature in the previous timestep (if it exists) and
    add it to the same tuple as the current feature. This allows for a much easier
    comparison between features to account for differences.

    Returns a dictionary with key being the bin range and value being the list
    of features that fall into that bin.

    Parameters:
        timeline (Timeline):
            The timeline containing the features.
        feature_property (str):
            The property of the features to be binned.
        bins (np.ndarray):
            The bin edges for the histogram.
        skip_first_frame (bool):
            Whether to skip the first frame in the timeline.
            Defaults to True.

    Returns:
    dict: A dictionary with bin ranges as keys and lists of features as values.
    """
    # First, set up the dictionary
    keys = [(bins[i], bins[i + 1]) for i in range(len(bins) - 1)]
    binned_features = {key: [] for key in keys}

    # Extract the specified property from each feature in the timeline
    frame_times = sorted(timeline.timeline.keys())
    first_frame_time = min(frame_times)

    for frame in timeline.timeline.values():
        if skip_first_frame and frame.time == first_frame_time:
            continue  # Skip the first frame if specified

        if not isinstance(frame, Frame):
            raise ValueError(f"Expected Frame instance, got {type(frame)}")

        # Get the previous frame to find features in
        prev_frame = timeline.get_previous_frame(frame.time)

        for feature in frame.features.values():
            # Get the bin-relevant property of the feature
            if callable(getattr(feature, feature_property, None)):
                feature_value = getattr(feature, feature_property)()
            else:
                feature_value = getattr(feature, feature_property, None)

            # Find the same feature in the previous frame (if it exists)
            prev_feature = prev_frame.features.get(feature.id)

            if feature_value is not None:
                # Find the appropriate bin for this feature value
                for i in range(len(bins) - 1):
                    if bins[i] <= feature_value < bins[i + 1]:
                        binned_features[(bins[i], bins[i + 1])].append(
                            (feature, prev_feature)
                        )
                        break

    return binned_features


def get_feature_distribution_data(
    timeline: Timeline,
    feature_property: str,
    bins: np.ndarray,
    skip_first_frame: bool = True,
) -> dict:
    """
    Combines the assign_features_to_bins and populate_feature_assignment_counts
    functions to return a dictionary with bin ranges as keys and counts of
    feature assignments as values.

    Parameters:
    timeline (Timeline):
        The timeline containing the features.
    feature_property (str):
        The property of the features to be binned.
    bins (np.ndarray):
        The bin edges for the histogram.
    skip_first_frame (bool):
        Whether to skip the first frame in the timeline. Defaults to True.

    Returns:
    dict:
        A dictionary with bin ranges as keys and counts of feature assignments
        as values.
    """
    binned_features = _assign_features_to_bins(
        timeline,
        feature_property=feature_property,
        bins=bins,
        skip_first_frame=skip_first_frame,
    )
    feature_assignment_counts = _populate_feature_assignment_counts(
        binned_features, feature_property=feature_property
    )
    return feature_assignment_counts


def _populate_feature_assignment_counts(
    binned_features: dict,
    feature_property: str,
) -> dict:
    """
    Populates the feature_assignment_counts dictionary based on the binned features.
    The possible categories of feature assignment are:]

    "persisting":
        Compared to the same feature in the previous frame, the current feature did not
        change size

    "growing":
        Compared to the same feature in the previous frame, the current grew larger
        without any other interaction

    "new":
        The feature is new in this frame and did not exist in the previous frame.
        It also did not split from a parent feature in the previous frame.

    "shrinking":
        Compared to the same feature in the previous frame, the current feature became
        smaller without any other interaction

    "dissipating":
        The feature existed in the previous frame but does not exist in the current
        frame. It also did not merge with another feature.

    "accreting":
        The feature in the current frame moved to a larger bin compared to the same
        feature in the previous frame. This feature also merged with another feature
        in the previous frame which contributed to the growth of the feature.

    "splitting_from":
        The feature in the current frame did not exist in the previous frame, but it
        did split from a parent feature in the previous frame.

    "fragmenting":
        The feature in the current frame existed in the previous frame, but it
        fragmented into multiple features in the current frame. The current feature
        is one of the fragments.


    Parameters:
        binned_features (dict):
            A dictionary with bin ranges as keys and lists of
            features as values.
        feature_property (str):
            The property of the features to be used for comparison.

    Returns:
    dict:
        A dictionary with bin ranges as keys and counts of feature
        assignments as values.
    """
    categories = [
        "persisting",
        "growing",
        "new",
        "accreting",
        "shrinking",
        "dissipating",
        "splitting_from",
        "fragmenting",
    ]

    feature_assignment_counts = {
        key: {cat: 0 for cat in categories} for key in binned_features
    }

    # Now, loop through all binned features and determine the
    # category of assignment for each feature
    for bin_range, features in binned_features.items():
        for feature, prev_feature in features:
            # Check if the current feature is dissipating
            # NOTE: this is not supported in older ST outputs.
            # See issues on GitHub for more details
            if feature.is_dissipating():
                feature_assignment_counts[bin_range]["dissipating"] += 1
                continue

            # Check if there is no previous feature to compare with
            if prev_feature is None:
                # Check if the current feature has a parent
                if feature.parent is not None:
                    feature_assignment_counts[bin_range]["splitting_from"] += 1
                elif feature.is_new():
                    # The feature is new in this frame
                    feature_assignment_counts[bin_range]["new"] += 1
                else:
                    print(
                        "False negative: Feature does not exist in previous frame, "
                        "but is not new and has no parent. This should not happen."
                    )
                    print(f"Feature ID: {feature.id}, Time: {feature.time}")
                    print(feature.summarise())
                continue

            # If there is a previous feature, compare the current feature with the
            # previous feature get the bin of the previous bin range
            if callable(getattr(prev_feature, feature_property, None)):
                prev_feature_value = getattr(prev_feature, feature_property)()
            else:
                prev_feature_value = getattr(prev_feature, feature_property, None)

            # Also get the current feature value
            if callable(getattr(feature, feature_property, None)):
                feature_value = getattr(feature, feature_property)()
            else:
                feature_value = getattr(feature, feature_property, None)

            # At this stage, we know the feature has changed bins
            # Check if it has grown/shrunk, or merged/fragmented
            if feature.accreted is not None:
                # The feature has accreted from another feature
                feature_assignment_counts[bin_range]["accreting"] += 1
                continue

            if feature.children is not None:
                # The feature has fragmented into multiple features
                feature_assignment_counts[bin_range]["fragmenting"] += 1
                continue

            # If the feature has not accreted or fragmented, then it has either
            # grown or shrunk
            # Or, we have run out of options and it should be assigned to persistence
            if feature_value > prev_feature_value:
                # The feature has grown into a larger bin
                feature_assignment_counts[bin_range]["growing"] += 1
                continue
            elif feature_value < prev_feature_value:
                # The feature has shrunk into a smaller bin
                feature_assignment_counts[bin_range]["shrinking"] += 1
                continue
            elif np.isclose(feature_value, prev_feature_value):
                # The feature is being assigned to persistence
                feature_assignment_counts[bin_range]["persisting"] += 1
                continue
            else:
                print(
                    "False negative: Feature has changed bins but does "
                    "not fit into any category."
                )
                print(f"Feature ID: {feature.id}, Time: {feature.time}")
                print(feature.summarise())
                print(
                    f"Previous Feature ID: {prev_feature.id}, Time: {prev_feature.time}"
                )
                print(prev_feature.summarise())

    return feature_assignment_counts


# Source - https://stackoverflow.com/a/49601444
# Posted by Ian Hincks, modified by community. See post 'Timeline' for change history
# Retrieved 2026-09-14, License - CC BY-SA 4.0


def adjust_lightness(color, amount=0.5):
    import colorsys

    import matplotlib.colors as mc

    try:
        c = mc.cnames[color]
    except:
        c = color
    c = colorsys.rgb_to_hls(*mc.to_rgb(c))
    return colorsys.hls_to_rgb(c[0], max(0, min(1, amount * c[1])), c[2])
