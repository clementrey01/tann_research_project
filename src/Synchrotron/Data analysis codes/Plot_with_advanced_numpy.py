# -*- coding: utf-8 -*-
"""
Created on Fri May 16 20:30:03 2025

@author: Clément Rey
"""

import matplotlib.pyplot as plt
import os
import json
import time
import numpy as np
from scipy.signal import savgol_filter
import warnings
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize


# ------------------------------------------------------------------------------------
#                                     FILES
# ------------------------------------------------------------------------------------
path = "/home/clement/Documents/Professionnel/ENS/M2/Stage//Synchrotron/data/"

# ------- STANDARD ---------

"HD standard"
# filename_ = "U4/U4_data.log"

"LD standard"
filename_ = "ULD1/ULD1_data.log"

"Axial graded standard test"
# filename_ = "A11/A11_data.log"


# -------- CYCLIC --------

"Cyclic LD"
# filename_ = "ULD7c/ULD7c_data.log"

"Axial graded cyclic"
# filename_ = "A12c/A12c_data.log"

"Cyclic HD"
# filename_ = "U3c/U3c_data.log"


# ------ BENCHMARK ------

"benchmark HD"
# filename_ = "U7c/U7c_data.log"

name = filename_.split("/")[0]
filename = path + filename_

## Organisation

# log : [time, number, displacement, force, velocity]
# data :  [time, force, displacement, velocity]


# ------------------------------------------------------------------------------------
#                              PARAMETERS AND OPTIONS
# ------------------------------------------------------------------------------------

## Geometry

SAMPLE_HEIGHT = 10  # mm
SAMPLE_AREA = 3.14 * 5**2  # mm^2


def compute_density(strain):
    return float("inf") if abs(1.0 - strain) < 1e-6 else 1.0 / (1.0 - strain)


density_str = "float('inf') if abs(1.0 - strain) < 1e-6 else 1.0 / (1.0 - strain)"

## Real time monitoring

AUTO_UPDATE = False


## Filtering and plotting

# Threshold from which to plot force-disp and force-strain plots (minutes)
TIME_THRESHOLD = 0
# Threshold of velocity = 0
VEL_THRESHOLD = 0.001
# Start displacement and strain when force above threshold
FORCE_THRESHOLD = 30
# Plot force-disp and force-strain with only data with non zero velocity
USE_THRESHOLDED_DATA = True


# Compression offset
def comp_offset(disp):
    return 81 + (0.07 + 0.1) / (0.14 + 0.05) * SAMPLE_AREA / SAMPLE_HEIGHT * disp


comp_str = "81 + (0.07 + 0.1) / (0.14 + 0.05) * SAMPLE_AREA / SAMPLE_HEIGHT * disp"


# Traction offset
def trac_offset(disp):
    return 31.3 + (-0.156 + 0.058) / (0.46 - 0.01) * SAMPLE_AREA / SAMPLE_HEIGHT * disp


trac_str = (
    "31.3 + (-0.156 + 0.058) / (0.46 - 0.01) * SAMPLE_AREA / SAMPLE_HEIGHT * disp"
)

## Postprocessing filters
# Filter unloading curves from a screw problem
FILTER_CURVES_SCREW = True
IDX1_THRESHOLD = 0.0
IDX2_THRESHOLD = 15.0

# Filter loading curve from relaxation dips
RELAX_FILTER = True

# Rescale relaxation stress in stress time curves
RESCALE = True

# Filter curve with Savitzki-Golay filter
SAVGOL = True

## EXPORT CURVES
EXPORT_JSON = False
output_file_ = name + ".json"
output_file = path + output_file_

PARAMETERS = (
    name,
    SAMPLE_HEIGHT,
    SAMPLE_AREA,
    TIME_THRESHOLD,
    VEL_THRESHOLD,
    FORCE_THRESHOLD,
    FILTER_CURVES_SCREW,
    [IDX1_THRESHOLD, IDX2_THRESHOLD],
    RELAX_FILTER,
    RESCALE,
    SAVGOL,
    density_str,
    comp_str,
    trac_str,
)


## Plotting setup
fig, axs = plt.subplots(2, 2, figsize=(12, 9.5))
plt.subplots_adjust(hspace=0.3, wspace=0.2)
strain_ax_orig_pos = axs[1][1].get_position().bounds
colorbar_ax = fig.add_axes(
    [0.91, 0.55, 0.01, 0.35]  # type: ignore
)  # x, y, width, height # type: ignore
# colorbar_ax = None
plt.ion()  # interactive mode

# Limits of the y axes
force_lim = np.array([0, 700])
stress_lim = force_lim / SAMPLE_AREA
# Title
fig.suptitle(f"Foam {name}", fontsize=16)


# ------------------------------------------------------------------------------------
#                                   UTILITIES
# ------------------------------------------------------------------------------------

## --------- LOADING DATA ----------


def load_data(filename):
    try:
        # Method 1: Pure NumPy approach (fastest for well-formatted files)
        data = np.loadtxt(filename, usecols=(0, 3, 2, 4), dtype=float)
        print("Number of unread lines : 0")
        return data
    except (ValueError, OSError, IndexError, IOError):
        # Fallback to your original working code
        data = []
        fail_lines = 0
        with open(filename, "r") as file:
            for line in file:
                d = line.split(" ")
                if len(d) < 5:
                    fail_lines += 1
                    continue
                data.append([float(d[0]), float(d[3]), float(d[2]), float(d[4])])
        print("Number of unread lines : {}".format(fail_lines))

        if not data:
            return None

        return np.array(data)


def extract_data(data):
    disp = -data[:, 2]
    time = data[:, 0] - data[0, 0]
    force = -data[:, 1]

    # Calculate velocity using numpy
    vel = np.zeros(len(disp) - 1)
    vel = (disp[1:] - disp[:-1]) / (time[1:] - time[:-1])

    # Keep first point in disp and force for proper segmentation
    disp_original_first = disp[0]
    disp = disp[1:]
    time = time[1:] / 60  # Convert to minutes
    force = force[1:]

    return time, force, disp, vel, disp_original_first


## ----- THRESHOLDING DATA ------


def threshold_by_time(time, force, disp, vel):
    index_threshold = np.searchsorted(time, TIME_THRESHOLD, side="right")
    if index_threshold == 0:
        index_threshold = 0

    # Until time threshold
    time_b = time[:index_threshold]
    force_b = force[:index_threshold]
    disp_b = disp[:index_threshold]
    vel_b = vel[:index_threshold]

    # After time threshold
    time_t = time[index_threshold:]
    force_t = force[index_threshold:]
    disp_t = disp[index_threshold:]
    vel_t = vel[index_threshold:]

    return time_b, force_b, disp_b, vel_b, time_t, force_t, disp_t, vel_t


def threshold_by_vel(time, force, disp, vel):
    # Create masks for threshold
    vel_mask = np.abs(vel) >= VEL_THRESHOLD
    inv_vel_mask = ~vel_mask

    # Values above the threshold
    time_d = time[vel_mask]
    force_d = force[vel_mask]
    disp_d = disp[vel_mask]

    # Values below the threshold
    time_i = time[inv_vel_mask]
    force_i = force[inv_vel_mask]
    disp_i = disp[inv_vel_mask]

    return time_d, force_d, disp_d, time_i, force_i, disp_i


def threshold_by_force(time, force, disp):
    index_threshold = np.searchsorted(force, FORCE_THRESHOLD, side="right")
    if index_threshold == len(force):  # If no value above threshold
        index_threshold = 0

    # Until force threshold
    time_b = time[:index_threshold]
    force_b = force[:index_threshold]
    disp_b = disp[:index_threshold]

    # After force threshold
    time_t = time[index_threshold:]
    force_t = force[index_threshold:]
    disp_t = disp[index_threshold:]

    return time_b, force_b, disp_b, time_t, force_t, disp_t


def sort_lists_first(list_1, list_2, list_3):
    # Convert lists to numpy arrays
    arr1 = np.array(list_1)
    arr2 = np.array(list_2)
    arr3 = np.array(list_3)

    # Get sorted indices
    sorted_indices = np.argsort(arr1)

    # Sort both arrays using the indices
    list_1_sorted = arr1[sorted_indices]
    list_2_sorted = arr2[sorted_indices]
    list_3_sorted = arr3[sorted_indices]

    return list_1_sorted, list_2_sorted, list_3_sorted


def split_loading_unloading(disp_values, force_values):
    # Convert to numpy arrays if they aren't already
    disp_values = np.array(disp_values)
    force_values = np.array(force_values)

    loading_segs = []
    unloading_segs = []

    current_disp = []
    current_force = []
    is_loading = None
    first_step = None  # 1 if loading, -1 if unloading

    # Add the first point regardless
    if len(disp_values) > 0:
        current_disp.append(disp_values[0])
        current_force.append(force_values[0])

    for i in range(len(disp_values) - 1):
        d0, d1 = disp_values[i], disp_values[i + 1]
        f0 = force_values[i]

        if d1 >= d0:
            # Loading
            if is_loading is False and current_disp:
                # Convert to numpy arrays before appending
                unloading_segs.append([np.array(current_disp), np.array(current_force)])
                if first_step is None:
                    first_step = -1
                current_disp, current_force = [], []
            is_loading = True
            if not current_disp or current_disp[-1] != d0:  # Avoid duplicates
                current_disp.append(d0)
                current_force.append(f0)
        else:
            # Unloading
            if is_loading is True and current_disp:
                # Convert to numpy arrays before appending
                loading_segs.append([np.array(current_disp), np.array(current_force)])
                if first_step is None:
                    first_step = 1
                current_disp, current_force = [], []
            is_loading = False
            if not current_disp or current_disp[-1] != d0:  # Avoid duplicates
                current_disp.append(d0)
                current_force.append(f0)

    # Append last segment
    if len(disp_values) > 0:
        if not current_disp or current_disp[-1] != disp_values[-1]:  # Avoid duplicates
            current_disp.append(disp_values[-1])
            current_force.append(force_values[-1])

        if is_loading:
            loading_segs.append([np.array(current_disp), np.array(current_force)])
            if first_step is None:
                first_step = 1
        else:
            unloading_segs.append([np.array(current_disp), np.array(current_force)])
            if first_step is None:
                first_step = -1

    if first_step == 1:  # First step is loading
        for k in range(len(loading_segs)):
            comp_offsets = comp_offset(loading_segs[k][0])
            mask = loading_segs[k][1] > comp_offsets
            offset_force = np.zeros_like(loading_segs[k][1])
            offset_force[mask] = loading_segs[k][1][mask] - comp_offsets[mask]
            loading_segs[k][1] = offset_force

        for seg in range(len(unloading_segs)):
            trac_offsets = trac_offset(unloading_segs[seg][0])
            mask = unloading_segs[seg][1] > trac_offsets
            offset_force_ = np.zeros_like(unloading_segs[seg][1])
            offset_force_[mask] = unloading_segs[seg][1][mask] - trac_offsets[mask]

            endpoint = loading_segs[seg][1][-1]
            mask_endpoint = offset_force_ > endpoint
            offset_force = offset_force_.copy()
            offset_force[mask_endpoint] = endpoint
            unloading_segs[seg][1] = offset_force

    elif first_step == -1:  # First step is unloading
        for seg in range(len(unloading_segs)):
            trac_offsets = trac_offset(unloading_segs[seg][0])
            mask = unloading_segs[seg][1] > trac_offsets
            offset_force_ = np.zeros_like(unloading_segs[seg][1])
            offset_force_[mask] = unloading_segs[seg][1][mask] - trac_offsets[mask]
            unloading_segs[seg][1] = offset_force_

        for k in range(len(loading_segs)):
            comp_offsets = comp_offset(loading_segs[k][0])
            mask = loading_segs[k][1] > comp_offsets
            offset_force = np.zeros_like(loading_segs[k][1])
            offset_force[mask] = loading_segs[k][1][mask] - comp_offsets[mask]

            if k < len(unloading_segs):
                endpoint = unloading_segs[k][1][-1]
                mask_endpoint = offset_force > endpoint
                offset_force[mask_endpoint] = endpoint
            loading_segs[k][1] = offset_force

    return loading_segs, unloading_segs


def split_segments_by_AB(XA, YA, ZA, XB, YB, ZB):
    XA = np.sort(np.asarray(XA))
    YA = np.asarray(YA)
    ZA = np.asarray(ZA)
    XB = np.sort(np.asarray(XB))
    YB = np.asarray(YB)
    ZB = np.asarray(ZB)

    ## ------------- Split segments by B --------------
    segments_A = []
    current_xA, current_yA, current_zA = [XA[0]], [YA[0]], [ZA[0]]

    # Pre-compute for optimization: find all XB values that could cause breaks
    XB_set = set(XB)  # O(1) lookup instead of O(n) array search

    for i in range(1, len(XA)):
        x0, x1 = XA[i - 1], XA[i]

        # Optimized check: instead of np.any((XB > x0) & (XB < x1))
        # Use binary search since XB is sorted
        left_idx = np.searchsorted(XB, x0, side="right")
        right_idx = np.searchsorted(XB, x1, side="left")
        has_xb_between = left_idx < right_idx

        if has_xb_between:
            shift = 0
            # Only compute mask if we need it
            if np.any(XB < x0):  # Quick check before expensive operations
                mask = XB < x0
                indices_before = np.where(mask)[0]
                xb_before = XB[indices_before]
                yb_before = YB[indices_before]

                # Vectorized diff computation
                if len(xb_before) > 1:
                    diffs = np.diff(xb_before)
                    gap_threshold = np.median(diffs) * 2
                    split_indices = np.where(diffs > gap_threshold)[0]

                    if len(split_indices) > 0:
                        last_segment_start = split_indices[-1] + 1
                    else:
                        last_segment_start = 0

                    yb_snippet = yb_before[last_segment_start:]

                    if len(yb_snippet) >= 2:
                        if yb_snippet[-1] - yb_snippet[0] >= 0:
                            reference_value = np.max(yb_snippet)
                        else:
                            reference_value = np.min(yb_snippet)
                    else:
                        reference_value = yb_snippet[0]

                    shift = reference_value - current_yA[0]

            # Convert to numpy arrays once instead of repeatedly
            segments_A.append(
                (
                    np.array(current_xA),
                    np.array(current_yA) + shift,
                    np.array(current_zA),
                )
            )
            current_xA, current_yA, current_zA = [], [], []

        current_xA.append(XA[i])
        current_yA.append(YA[i])
        current_zA.append(ZA[i])

    # Don't forget the last segment
    if current_xA:
        segments_A.append(
            (np.array(current_xA), np.array(current_yA), np.array(current_zA))
        )

    ## ------------- Split segments by A --------------
    segments_B = []
    current_xB, current_yB, current_zB = [XB[0]], [YB[0]], [ZB[0]]

    # Check if RELAX_FILTER exists in global scope
    relax_filter = globals().get("RELAX_FILTER", False)

    if relax_filter:
        for i in range(1, len(XB)):
            x0, x1 = XB[i - 1], XB[i]

            # Optimized check using binary search
            left_idx = np.searchsorted(XA, x0, side="right")
            right_idx = np.searchsorted(XA, x1, side="left")
            has_xa_between = left_idx < right_idx

            if has_xa_between:
                # Convert to arrays once
                x_arr = np.array(current_xB)
                y_arr = np.array(current_yB)
                z_arr = np.array(current_zB)

                # Apply filter if previous segment exists and both are increasing
                if segments_B:
                    prev_x, prev_y, prev_z = segments_B[-1]
                    is_prev_increasing = prev_y[-1] - prev_y[0] > 0
                    is_curr_increasing = (
                        y_arr[-1] - y_arr[0] > 0 if len(y_arr) > 1 else False
                    )

                    if is_prev_increasing and is_curr_increasing:
                        prev_y_max = np.max(prev_y)
                        mask = y_arr >= prev_y_max
                        y_index = np.where(prev_y == prev_y_max)[0][0]
                        x_arr = x_arr[mask]
                        y_arr = y_arr[mask]
                        z_arr = z_arr[mask]

                        segments_B[-1] = (
                            prev_x[: y_index + 1],
                            prev_y[: y_index + 1],
                            prev_z[: y_index + 1],
                        )

                        # Only update if the array is still non-empty
                        if len(y_arr) > 1:
                            segments_B.append((x_arr, y_arr, z_arr))
                    else:
                        segments_B.append((x_arr, y_arr, z_arr))
                else:
                    segments_B.append((x_arr, y_arr, z_arr))

                current_xB, current_yB, current_zB = [], [], []

            current_xB.append(XB[i])
            current_yB.append(YB[i])
            current_zB.append(ZB[i])

        # Don't forget the last segment
        if current_xB:
            segments_B.append(
                (np.array(current_xB), np.array(current_yB), np.array(current_zB))
            )

    else:
        for i in range(1, len(XB)):
            x0, x1 = XB[i - 1], XB[i]

            # Optimized check using binary search
            left_idx = np.searchsorted(XA, x0, side="right")
            right_idx = np.searchsorted(XA, x1, side="left")
            has_xa_between = left_idx < right_idx

            if has_xa_between:
                segments_B.append(
                    (np.array(current_xB), np.array(current_yB), np.array(current_zB))
                )
                current_xB, current_yB, current_zB = [], [], []

            current_xB.append(XB[i])
            current_yB.append(YB[i])
            current_zB.append(ZB[i])

        # Don't forget the last segment
        if current_xB:
            segments_B.append(
                (np.array(current_xB), np.array(current_yB), np.array(current_zB))
            )

    return segments_A, segments_B


## ------ FILTERING DATA -------


def low_pass_filter(signal, cutoff_ratio=0.1):
    # FFT
    freq_signal = np.fft.fft(signal)
    n = len(signal)

    # Create a mask to keep only the low frequencies
    cutoff = int(cutoff_ratio * n)
    mask = np.zeros(n)
    mask[:cutoff] = 1
    mask[-cutoff:] = 1  # Mirror for negative frequencies

    # Apply mask and inverse FFT
    filtered_signal = np.fft.ifft(freq_signal * mask).real
    return freq_signal, filtered_signal


def smooth_curve(raw_list, window_size, pad_last=False):
    # Use numpy's convolve for moving average
    smooth_list = np.convolve(
        raw_list, np.ones(window_size) / window_size, mode="valid"
    )
    # Pad the end with zeros to match original length
    pad_size = len(raw_list) - len(smooth_list)
    if pad_size > 0:
        if pad_last:
            pad_value = raw_list[-pad_size]
            smooth_list = np.pad(
                smooth_list, (0, pad_size), "constant", constant_values=(0, pad_value)
            )
        else:
            smooth_list = np.pad(smooth_list, (0, pad_size), "constant")

    return smooth_list


def deriv_curve(x_list, y_list):
    # Calculate the derivative of the stress with respect to strain
    x_diff = np.diff(x_list)
    y_diff = np.diff(y_list)

    # Handle division by zero
    dev_y = np.zeros_like(x_list)
    nonzero_indices = np.where(x_diff != 0)[0]
    dev_y[nonzero_indices] = y_diff[nonzero_indices] / x_diff[nonzero_indices]
    dev_y[-1] = dev_y[-2] if len(dev_y) > 1 else 0

    return dev_y


def data_filtering(
    seg, disp_offset, strain_plot, IDX1_THRESHOLD=0.0, IDX2_THRESHOLD=15.0
):
    # Normalize the displacement and force values using numpy
    disp_0 = disp_offset[0]
    norm_eps = (seg[0] - disp_0) / SAMPLE_HEIGHT
    norm_sig = seg[1] / SAMPLE_AREA

    # Calculate the derivative of stress wrt strain
    smooth_sig = smooth_curve(norm_sig, window_size=5)
    dev_sig = deriv_curve(norm_eps, smooth_sig)

    # Find the first index where dev_sig >= 20
    i_values = np.where(np.abs(dev_sig) >= 20)[0]
    if len(i_values) > 0:
        i = i_values[0]
        dev_sig[: i + 1] = dev_sig[i]

    if abs(np.max(dev_sig)) < 25:
        norm_sig_cut = norm_sig
        norm_eps_cut = norm_eps
    else:
        idx1_values = np.where(dev_sig < IDX1_THRESHOLD)[0]
        if len(idx1_values) == 0:
            IDX1_THRESHOLD = 0.0
            while len(idx1_values) == 0:
                IDX1_THRESHOLD += 10  # Increment the threshold by a value (adjustable)
                idx1_values = np.where(dev_sig < IDX1_THRESHOLD)[0]

        idx1 = idx1_values[0] if len(idx1_values) > 0 else 0

        # Find from the back the first index where dev_sig > IDX2_THRESHOLD
        idx2_values = np.where(dev_sig > IDX2_THRESHOLD)[0]
        idx2 = idx2_values[-1] if len(idx2_values) > 0 else len(dev_sig) - 1

        if idx2 > 0.7 * len(dev_sig):
            # Find indices where dev_sig > 15.0 from idx2 downwards
            for i in range(idx2 - 1, -1, -1):
                if dev_sig[i] > 15.0:
                    idx2 = i  # Update idx2 with the next valid index
                    break

        shift = norm_eps[idx2 + 1] - norm_eps[idx1]

        # Create new arrays using numpy concatenation
        norm_sig_before = norm_sig[:idx1]
        norm_sig_after = norm_sig[idx2 + 1 :]
        zeros_pad = np.zeros(idx2 + 1 - idx1)
        norm_sig_cut = np.concatenate((norm_sig_before, norm_sig_after, zeros_pad))

        norm_eps_before = norm_eps[:idx1]
        norm_eps_after = norm_eps[idx2 + 1 :] - shift
        norm_eps_end = norm_eps[-(idx2 + 1 - idx1) :]
        norm_eps_cut = np.concatenate((norm_eps_before, norm_eps_after, norm_eps_end))

    return norm_eps_cut, norm_sig_cut


## -------- PLOTTING DATA --------


def plot_stress_time(
    ax, time_i, force_i, disp_i, time_d, force_d, disp_d, RESCALE=True
):
    if RESCALE:
        # Smooth force curve to find outliers
        smooth_force = smooth_curve(force_i, window_size=15)

        diff = np.abs(force_i - smooth_force)
        peaks_mask = diff > 10
        # Calculate the derivative of the stress with respect to strain
        # to find outliers
        prederiv = smooth_curve(force_i, window_size=80)
        forcediff = deriv_curve(time_i, prederiv)
        dmask = forcediff > 50

        # Merge both masks
        merged_mask = peaks_mask | dmask

        merged_time, merged_force, merged_disp = (
            time_i[~merged_mask],
            smooth_force[~merged_mask],
            disp_i[~merged_mask],
        )

        segments_A, segments_B = split_segments_by_AB(
            merged_time, merged_force, merged_disp, time_d, force_d, disp_d
        )

        color_map = plt.get_cmap(
            "tab10"
        )  # Alternatives: 'tab20', 'Set1', 'Set3', 'Dark2'

        num_colors = color_map.N  # Total number of distinct colors available

        colors_A = [color_map(i % num_colors) for i in range(len(segments_A))]

        segxA, segyA = (
            np.array([]),
            np.array([]),
        )

        for (x_segA, y_segA, _), color in zip(segments_A, colors_A):
            segxA = np.concatenate([segxA, x_segA])
            segyA = np.concatenate([segyA, y_segA])

        ax.plot(
            segxA,
            segyA / SAMPLE_AREA,
            label="Corrected relaxation stress",
            color="Blue",
        )

    else:
        segments_A, segments_B = split_segments_by_AB(
            time_i, force_i, disp_i, time_d, force_d, disp_d
        )

    ax.scatter(
        time_d, force_d / SAMPLE_AREA, label="Real Increasing stress", color="red"
    )

    ax.plot(
        time_i,
        force_i / SAMPLE_AREA,
        label="Raw Relaxation stress",
        color="blue",
        alpha=0.1 if RESCALE else 1,
    )

    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Stress (MPa)")
    # ax.set_ylim(-100, 700)
    ax.legend()
    ax.set_title("Stress with respect to time")

    return segments_A, segments_B


def plot_stress_strain_load_unload(
    ax,
    loading_segments,
    unloading_segments,
    disp_offset,
    strain_plot,
    segments_B,
    RELAX_FILTER=True,
    SAVGOL=True,
    FILTER_CURVES_SCREW=True,
):
    loading_filtered = []
    unloading_filtered = []

    notrelax = not (RELAX_FILTER)
    SAVGOLT = SAVGOL & notrelax
    min_stress, max_stress = 0, 0
    # color_map = plt.get_cmap("tab10")
    # colors = [color_map(i + 1 % color_map.N) for i in range(len(loading_segments))]
    # colorsB = [color_map(i % color_map.N) for i in range(len(segments_B))]

    for seg in loading_segments:
        norm_eps = (seg[0] - disp_offset[0]) / SAMPLE_HEIGHT
        norm_sig = seg[1] / SAMPLE_AREA

        if SAVGOLT:
            smooth_sig = savgol_filter(
                norm_sig, window_length=53, polyorder=2, mode="nearest"
            )
            smooth_sig = np.clip(smooth_sig, a_min=0, a_max=None)
            smooth_sig[smooth_sig < 0.03] = 0

            loading_filtered.append(list([norm_eps, smooth_sig]))

            ax.plot(
                norm_eps,
                smooth_sig,
                color="blue",
                linewidth=2,
                label="Savgol loading"
                if "Savgol loading" not in ax.get_legend_handles_labels()[1]
                else "",
            )

        min_stress = min(min_stress, np.min(norm_sig))
        max_stress = max(max_stress, np.max(norm_sig))

        ax.plot(
            norm_eps,
            norm_sig,
            color="blue",
            linewidth=2,
            label="Loading"
            if "Loading" not in ax.get_legend_handles_labels()[1]
            else "",
            alpha=0.3 if (SAVGOL | RELAX_FILTER) else 1.0,
        )

    for seg in unloading_segments:
        if FILTER_CURVES_SCREW:
            norm_eps, norm_sig = data_filtering(
                seg, disp_offset, strain_plot, IDX1_THRESHOLD=0.0, IDX2_THRESHOLD=15.0
            )

            if not (SAVGOL) and not (RELAX_FILTER):
                loading_filtered.append(list([norm_eps, norm_sig]))

        else:
            norm_eps = (seg[0] - disp_offset[0]) / SAMPLE_HEIGHT
            norm_sig = seg[1] / SAMPLE_AREA

        if SAVGOLT:
            smooth_sig = savgol_filter(
                norm_sig, window_length=53, polyorder=2, mode="nearest"
            )
            smooth_sig = np.clip(smooth_sig, a_min=0, a_max=None)
            smooth_sig[smooth_sig < 0.03] = 0

            unloading_filtered.append(list([norm_eps, smooth_sig]))

            ax.plot(
                norm_eps,
                smooth_sig,
                color="red",
                linewidth=2,
                label="Savgol unloading"
                if "Savgol unloading" not in ax.get_legend_handles_labels()[1]
                else "",
            )

        min_stress = min(min_stress, np.min(norm_sig))  # type: ignore
        max_stress = max(max_stress, np.max(norm_sig))  # type: ignore

        ax.plot(
            norm_eps,
            norm_sig,
            color="red",
            linestyle="--",
            linewidth=2,
            label="Unloading"
            if "Unloading" not in ax.get_legend_handles_labels()[1]
            else "",
            alpha=0.3 if (SAVGOL | RELAX_FILTER) else 1.0,
        )

    if RELAX_FILTER:
        dispB_, forceB_ = np.array([]), np.array([])

        for _, force, disp in segments_B:
            dispB_ = np.concatenate([dispB_, disp])
            forceB_ = np.concatenate([forceB_, force])

        loadB, unloadB = split_loading_unloading(dispB_, forceB_)

        for i, seg in enumerate(loadB):
            norm_eps = (seg[0] - disp_offset[0]) / SAMPLE_HEIGHT
            norm_sig = seg[1] / SAMPLE_AREA

            if SAVGOL:
                smooth_sig = savgol_filter(
                    norm_sig, window_length=53, polyorder=2, mode="nearest"
                )
                smooth_sig = np.clip(smooth_sig, a_min=0, a_max=None)
                smooth_sig[smooth_sig < 0.03] = 0

                loading_filtered.append(list([norm_eps, smooth_sig]))

                ax.plot(
                    norm_eps,
                    smooth_sig,
                    color="blue",
                    linewidth=2,
                    label="Loading relax filter"
                    if "Loading relax filter" not in ax.get_legend_handles_labels()[1]
                    else "",
                )

            else:
                loading_filtered.append(list([norm_eps, norm_sig]))

                ax.plot(
                    norm_eps,
                    norm_sig,
                    color="blue",
                    linewidth=2,
                    label="Loading relax filter"
                    if "Loading relax filter" not in ax.get_legend_handles_labels()[1]
                    else "",
                )

        for seg in unloadB:
            if FILTER_CURVES_SCREW:
                norm_eps, norm_sig = data_filtering(
                    seg,
                    disp_offset,
                    strain_plot,
                    IDX1_THRESHOLD=0.0,
                    IDX2_THRESHOLD=15.0,
                )

                if not (SAVGOL) and not (RELAX_FILTER):
                    unloading_filtered.append(list([norm_eps, norm_sig]))

            else:
                norm_eps = (seg[0] - disp_offset[0]) / SAMPLE_HEIGHT
                norm_sig = seg[1] / SAMPLE_AREA

            if SAVGOL:
                smooth_sig = savgol_filter(
                    norm_sig, window_length=31, polyorder=2, mode="nearest"
                )
                smooth_sig = np.clip(smooth_sig, a_min=0, a_max=None)
                smooth_sig[smooth_sig < 0.03] = 0
                startpoint = np.where(norm_eps == np.max(norm_eps))[0][0]
                endpoint = np.where(norm_eps == np.min(norm_eps))[0][0]
                smooth_eps = np.copy(norm_eps)
                smooth_sig[0] = norm_sig[startpoint]
                smooth_eps[0] = norm_eps[startpoint]
                smooth_sig[-1] = norm_sig[endpoint]
                smooth_eps[-1] = norm_eps[endpoint]

                unloading_filtered.append(list([norm_eps, smooth_sig]))

                ax.plot(
                    smooth_eps,
                    smooth_sig,
                    color="red",
                    linestyle="--",
                    linewidth=2,
                    label="Unloading relax filter"
                    if "Unloading relax filter" not in ax.get_legend_handles_labels()[1]
                    else "",
                )

            else:
                unloading_filtered.append(list([norm_eps, norm_sig]))

                ax.plot(
                    norm_eps,
                    norm_sig,
                    color="red",
                    linestyle="--",
                    linewidth=2,
                    label="Unloading relax filter"
                    if "Unloading relax filter" not in ax.get_legend_handles_labels()[1]
                    else "",
                )

    # ax.set_xlim(np.min(strain_plot) - 0.02, np.max(strain_plot) + 0.02)
    # ax.set_ylim(min_stress - 0.05, max_stress + 0.05)
    ax.set_xlabel("Strain (mm/mm)")
    ax.set_ylabel("Stress (MPa)")
    # ax.set_ylim(*stress_lim)
    ax.legend()
    ax.grid()
    ax.set_title("Engineering stress with respect to engineering strain")

    return loading_filtered, unloading_filtered


def plot_vel_time(ax, time, vel):
    ax.plot(time, vel)
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Velocity (mm/s)")
    ax.set_title("Velocity with respect to time")


def plot_stress_strain_density(ax, strain_plot, stress_plot, density, cmap):
    if (
        len(strain_plot) > 0
        and len(stress_plot) > 0
        and len(strain_plot) == len(stress_plot)
    ):
        # Convert to numpy arrays if not already
        strain_np = np.array(strain_plot)
        stress_np = np.array(stress_plot)

        points = np.column_stack((strain_np, stress_np)).reshape(-1, 1, 2)
        if len(points) > 1:
            segments = np.concatenate([points[:-1], points[1:]], axis=1)
            norm = Normalize(vmin=np.min(density), vmax=np.max(density))
            lc = LineCollection(segments, cmap=cmap, norm=norm)  # type: ignore
            lc.set_array(np.array(density[: len(segments)]))
            lc.set_linewidth(2)
            ax.add_collection(lc)
            ax.set_xlim(np.min(strain_np) - 0.02, np.max(strain_np) + 0.02)
            ax.set_ylim(np.min(stress_np) - 0.1, np.max(stress_np) + 0.1)
            ax.set_xlabel("Strain (mm/mm)")
            ax.set_ylabel("Stress (MPa)")
            ax.set_title(
                "Engineering stress with respect to engineering strain with density colorbar"
            )
            global colorbar_ax
            # Add new colorbar and store its axes
            ax.set_position(
                [
                    strain_ax_orig_pos[0],
                    strain_ax_orig_pos[1],
                    strain_ax_orig_pos[2],
                    strain_ax_orig_pos[3],
                ]
            )

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")

            bbox = ax.get_position()
            colorbar_ax.set_position([bbox.x1, bbox.y0, 0.01, bbox.height])
            colorbar_ax.clear()
            cbar = plt.colorbar(lc, cax=colorbar_ax, orientation="vertical")
            cbar.set_label("Density (kg/m3)")
            colorbar_ax = cbar.ax

        else:
            ax.plot(strain_np, stress_np, color="green", label="Stress vs Strain")
            ax.set_xlabel("Strain (mm/mm)")
            ax.set_ylabel("Stress (MPa)")
            ax.legend()
            ax.set_title(
                "Engineering stress with respect to engineering strain with density colorbar"
            )
    else:
        ax.text(
            0.5,
            0.5,
            "Not enough data for strain-strain plot",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_axis_off()


## -------- EXPORTING DATA --------


def export_to_json(
    output_path,
    raw_time,
    raw_force,
    raw_disp,
    raw_vel,
    time_zero,
    stress_zero,
    time_vel,
    stress_vel,
    segments_zero,
    segments_vel,
    segments_loading_raw,
    segments_unloading_raw,
    segments_loading_filtered,
    segments_unloading_filtered,
):
    json_data = {
        "PARAMETERS": {
            "name": name,
            "sample_height": SAMPLE_HEIGHT,
            "sample_area": SAMPLE_AREA,
            "time_threshold": TIME_THRESHOLD,
            "vel_threshold": VEL_THRESHOLD,
            "force_threshold": FORCE_THRESHOLD,
            "filter_curves_screw": FILTER_CURVES_SCREW,
            "screw_threshold": [IDX1_THRESHOLD, IDX2_THRESHOLD],
            "relax_filter": RELAX_FILTER,
            "rescale": RESCALE,
            "savgol": SAVGOL,
            "density": density_str,
            "comp_offset": comp_str,
            "trac_offset": trac_str,
        },
        "DATA": {
            "raw": {
                "raw_time": raw_time,
                "raw_force": raw_force,
                "raw_disp": raw_disp,
                "raw_vel": raw_vel,
            },
            "stress_time": {
                "raw": {
                    "time_zero": time_zero,
                    "stress_zero": stress_zero,
                    "time_vel": time_vel,
                    "stress_vel": stress_vel,
                },
                "rescaled": {
                    "segments_zero": segments_zero,
                    "segments_vel": segments_vel,
                },
            },
            "stress_strain": {
                "raw": {
                    "segments_loading_raw": segments_loading_raw,
                    "segments_unloading_raw": segments_unloading_raw,
                },
                "filtered": {
                    "segments_loading_filtered": segments_loading_filtered,
                    "segments_unloading_filtered": segments_unloading_filtered,
                },
            },
        },
    }

    def convert_ndarrays(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_ndarrays(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_ndarrays(v) for v in obj]
        elif isinstance(obj, tuple):
            return tuple(convert_ndarrays(v) for v in obj)
        else:
            return obj

    json_data = convert_ndarrays(json_data)

    with open(output_path, "w") as f:
        json.dump(json_data, f)

    print(f"JSON data exported to {output_file}")


# ------------------------------------------------------------------------------------
#                                   MAIN FUNCTION
# ------------------------------------------------------------------------------------


def load_and_plot():
    try:
        ## DATA

        data = load_data(filename)

        # Extract lists

        time_, force, disp, vel, disp_original_first = extract_data(data)

        ## Split data between data used or not for stress strain curve

        # Threshold by time : only data above threshold is plotted for stress strain

        time_b, force_b, disp_b, _, time_t, force_t, disp_t, vel_t = threshold_by_time(
            time_, force, disp, vel
        )

        # Threshold by velocity the data above the time treshold
        # The data below the time threshold is not plotted for stress strain anyways

        time_d, force_d, disp_d, time_i, force_i, disp_i = threshold_by_vel(
            time_t, force_t, disp_t, vel_t
        )

        # Threshold by force the data above velocity threshold
        # The data is plotted for stress strain curves only after it reaches a threshold

        time_g, force_g, disp_g, _, force_d1, disp_d1 = threshold_by_force(
            time_d, force_d, disp_d
        )

        # Add data below time threshold and below force threshold to data below vel threshold
        # Convert to numpy arrays for concatenation

        time_b_np = np.array(time_b) if not isinstance(time_b, np.ndarray) else time_b
        time_i_np = np.array(time_i) if not isinstance(time_i, np.ndarray) else time_i
        time_g_np = np.array(time_g) if not isinstance(time_g, np.ndarray) else time_g

        force_b_np = (
            np.array(force_b) if not isinstance(force_b, np.ndarray) else force_b
        )
        force_i_np = (
            np.array(force_i) if not isinstance(force_i, np.ndarray) else force_i
        )
        force_g_np = (
            np.array(force_g) if not isinstance(force_g, np.ndarray) else force_g
        )

        disp_b_np = np.array(disp_b) if not isinstance(disp_b, np.ndarray) else disp_b
        disp_i_np = np.array(disp_i) if not isinstance(disp_i, np.ndarray) else disp_i
        disp_g_np = np.array(disp_g) if not isinstance(disp_g, np.ndarray) else disp_g

        # Combine arrays
        time_i = np.concatenate((time_b_np, time_i_np, time_g_np))
        force_i = np.concatenate((force_b_np, force_i_np, force_g_np))
        disp_i = np.concatenate((disp_b_np, disp_i_np, disp_g_np))

        # Sort arrays

        time_i, force_i, disp_i = sort_lists_first(time_i, force_i, disp_i)

        # -----------------------------------------------

        if USE_THRESHOLDED_DATA:
            disp_plot = disp_d1
            force_plot = force_d1
        else:
            disp_plot = disp
            force_plot = force

        # Make sure we use the original first displacement for proper strain calculation

        disp_offset = disp_original_first

        stress_plot = force_plot / SAMPLE_AREA
        strain_plot = (disp_plot - disp_offset) / SAMPLE_HEIGHT
        density = np.array([compute_density(s) for s in strain_plot])

        # Compute loading/unloading segments regardless of mode

        loading_segments, unloading_segments = split_loading_unloading(
            disp_plot, force_plot
        )

        # -----------------------------------------------

        ## Creating density colormap
        # -----------------------------------------------
        custom_cmap = plt.cm.viridis  # type: ignore

        ## PLOTTING
        # -----------------------------------------------
        # plt.figure(figsize=(15,6))
        for ax_row in axs:
            for ax in ax_row:
                ax.clear()

        segments_A, segments_B = plot_stress_time(
            axs[0][0], time_i, force_i, disp_i, time_d, force_d, disp_d, RESCALE=RESCALE
        )

        force_i /= SAMPLE_AREA
        force_d /= SAMPLE_AREA

        for seg in loading_segments:
            seg = np.array(seg)
            seg[0] = (seg[0] - disp_offset) / SAMPLE_HEIGHT
            seg[1] = seg[1] / SAMPLE_AREA
        for seg in unloading_segments:
            seg = np.array(seg)
            seg[0] = (seg[0] - disp_offset) / SAMPLE_HEIGHT
            seg[1] = seg[1] / SAMPLE_AREA

        for seg in segments_A:
            seg = np.array(seg)
            seg[2] = (seg[2] - disp_offset) / SAMPLE_HEIGHT
            seg[1] /= SAMPLE_AREA

        for seg in segments_B:
            seg = np.array(seg)
            seg[2] = (seg[2] - disp_offset) / SAMPLE_HEIGHT
            seg[1] /= SAMPLE_AREA

        loading_filtered, unloading_filtered = plot_stress_strain_load_unload(
            axs[0][1],
            loading_segments,
            unloading_segments,
            np.array([disp_offset]),
            strain_plot,
            segments_B,
            RELAX_FILTER=RELAX_FILTER,
            SAVGOL=SAVGOL,
            FILTER_CURVES_SCREW=FILTER_CURVES_SCREW,
        )

        plot_vel_time(axs[1][0], time_, vel)

        plot_stress_strain_density(
            axs[1][1], strain_plot, stress_plot, density, custom_cmap
        )

        plt.draw()
        # plt.pause(0.1)

        if EXPORT_JSON:
            return (
                time_,
                force,
                disp,
                vel,
                time_i,
                force_i,
                time_d,
                force_d,
                segments_A,
                segments_B,
                loading_segments,
                unloading_segments,
                loading_filtered,
                unloading_filtered,
            )

    except Exception as e:
        print("{}".format(e))


# ------------------------------------------------------------------------------------
#                                   SCRIPT
# ------------------------------------------------------------------------------------


if AUTO_UPDATE:
    i = 0
    last_mtime = 0

    try:
        while True:
            mtime = os.path.getmtime(filename)
            if mtime != last_mtime:
                i += 1
                print("\n------------------------------------------------")
                print("{}".format(i))
                print("Watching file for updates... Press Ctrl+C to stop.")
                load_and_plot()
                # print("Number of unread lines : {}".format(fail_lines))
                last_mtime = mtime
            time.sleep(10)
    except KeyboardInterrupt:
        print("\nStopped.")
        plt.ioff()
        plt.show()
else:
    if EXPORT_JSON:
        args = load_and_plot()
        export_to_json(output_file, *args)  # type: ignore

    else:
        load_and_plot()

    plt.ioff()
    plt.show()
