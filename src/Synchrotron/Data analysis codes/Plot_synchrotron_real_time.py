# -*- coding: utf-8 -*-
"""
Created on Fri May 16 20:30:03 2025

@author: ANATOMIX
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

## FILES
# -----------------------------------------------
path = "/home/clement/Documents/Professionnel/ENS/M2/Stage//Synchrotron/data/"
# filename = 'U1T/U1T_data.log'
# filename = "U4/U4_data.log"
filename = 'ULD1/ULD1_data.log'
# filename = "A11/A11_data.log"
# filename = "ULD7c/ULD7c_data.log"
# filename = 'A12c/A12c_data.log'
filename = path + filename

# log : [time, ?, displacement, force, velocity]

# data :  [time, force, displacement, velocity]
data = []
vel_threshold = 0.005
force_threshold = 70
use_thresholded_data = True
# -----------------------------------------------


## DATA
# -----------------------------------------------
with open(filename, "r") as file:
    for line in file:
        d = line.split(" ")
        data.append([float(d[0]), float(d[3]), float(d[2]), float(d[4])])

origin_time, origin_disp, origin_force, origin_vel = data[0]

time_r, time_i, force_tr, force_ti, force_d, disp, vel, time = (
    [],
    [],
    [],
    [],
    [],
    [],
    [],
    [],
)

disp = [-data[i][2] for i in range(len(data))]
time = [data[i][0] - data[0][0] for i in range(len(data))]
force = [-data[i][1] for i in range(len(data))]

for i in range(len(disp) - 1):
    vel.append((disp[i + 1] - disp[i]) / (time[i + 1] - time[i]))

disp = disp[1:]
time = time[1:]
force = force[1:]
# -----------------------------------------------


## LOADING DATA
# -----------------------------------------------
force_d = [force[i] for i in range(len(vel)) if abs(vel[i]) > vel_threshold]
disp_d = [disp[i] for i in range(len(vel)) if abs(vel[i]) > vel_threshold]
time_d = [time[i] for i in range(len(vel)) if abs(vel[i]) > vel_threshold]

if force_d:
    first_disp = next((x[0] for x in enumerate(force_d) if x[1] > force_threshold), 0)
    disp_d1 = disp_d[first_disp:]
    force_d1 = force_d[first_disp:]
    time_d1 = time_d[first_disp:]
else:
    disp_d1 = []
    force_d1 = []
    time_d1 = []
# -----------------------------------------------


## RELAXATION DATA
# -----------------------------------------------
force_i = [force[i] for i in range(len(vel)) if abs(vel[i]) < vel_threshold]
disp_i = [disp[i] for i in range(len(vel)) if abs(vel[i]) < vel_threshold]
time_i = [time[i] for i in range(len(vel)) if abs(vel[i]) < vel_threshold]
# -----------------------------------------------


## Splitting loading and unloading
# -----------------------------------------------
def split_loading_unloading(disp_values, force_values):
    loading_segs = []
    unloading_segs = []

    current_disp = []
    current_force = []
    is_loading = None

    for i in range(len(disp_values) - 1):
        d0, d1 = disp_values[i], disp_values[i + 1]
        f0, _ = force_values[i], force_values[i + 1]

        if d1 >= d0:
            # Loading
            if is_loading is False and current_disp:
                unloading_segs.append((current_disp, current_force))
                current_disp, current_force = [], []
            is_loading = True
            current_disp.append(d0)
            current_force.append(f0)
        else:
            # Unloading
            if is_loading is True and current_disp:
                loading_segs.append((current_disp, current_force))
                current_disp, current_force = [], []
            is_loading = False
            current_disp.append(d0)
            current_force.append(f0)

    # Append last segment
    current_disp.append(disp_values[-1])
    current_force.append(force_values[-1])
    if is_loading:
        loading_segs.append((current_disp, current_force))
    else:
        unloading_segs.append((current_disp, current_force))

    return loading_segs, unloading_segs


if use_thresholded_data:
    disp_plot = disp_d1
    force_plot = force_d1
else:
    disp_plot = disp
    force_plot = force

# Strain and density always based on disp_plot
if disp_plot:
    strain_plot = [(disp_plot[i] - disp_plot[0]) / 10.0 for i in range(len(disp_plot))]
    try:
        density = [1.0 / (1.0 - s) if (1.0 - s) != 0 else 0.0 for s in strain_plot]
    except ZeroDivisionError:
        density = [0.0 for _ in strain_plot]
else:
    strain_plot = []
    density = []

# Compute loading/unloading segments regardless of mode
loading_segments, unloading_segments = split_loading_unloading(disp_plot, force_plot)
# -----------------------------------------------


## Creating ddensity colormap
# -----------------------------------------------
custom_cmap = plt.cm.viridis  # type: ignore
# Prepare line segments
density = np.array(density)


## PLOTTING
# -----------------------------------------------
plt.figure(figsize=(15, 6))

plt.subplot(2, 2, 1)
plt.plot(time_i, force_i, label="Relaxation force", color="blue")
plt.scatter(time_d, force_d, label="Increasing force", color="red")
plt.xlabel("Time")
plt.ylabel("Force (N)")
plt.legend()

plt.subplot(2, 2, 2)
for seg in loading_segments:
    plt.plot(
        seg[0],
        seg[1],
        color="blue",
        linewidth=2,
        label="Loading"
        if "Loading" not in plt.gca().get_legend_handles_labels()[1]
        else "",
    )
for seg in unloading_segments:
    plt.plot(
        seg[0],
        seg[1],
        color="red",
        linestyle="--",
        linewidth=2,
        label="Unloading"
        if "Unloading" not in plt.gca().get_legend_handles_labels()[1]
        else "",
    )
plt.xlabel("Displacement (mm)")
plt.ylabel("Force (N)")
plt.legend()

plt.subplot(2, 2, 3)
plt.plot(time, vel)
plt.xlabel("Time")
plt.ylabel("Velocity")

ax = plt.subplot(2, 2, 4)

if strain_plot and force_plot and len(strain_plot) == len(force_plot):
    points = np.array([strain_plot, force_plot]).T.reshape(-1, 1, 2)
    if len(points) > 1:
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        norm = Normalize(vmin=min(density), vmax=max(density))
        lc = LineCollection(segments, cmap=custom_cmap, norm=norm)  # type: ignore
        lc.set_array(np.array(density[: len(segments)]))
        lc.set_linewidth(2)
        ax.add_collection(lc)
        ax.set_xlim(min(strain_plot), max(strain_plot))
        ax.set_ylim(min(force_plot), max(force_plot))
        ax.set_xlabel("Strain (mm/mm)")
        ax.set_ylabel("Force (N)")
        cbar = plt.colorbar(lc, orientation="horizontal", ax=ax, pad=0.2)
        cbar.set_label("Density (kg/m3)")
    else:
        ax.plot(strain_plot, force_plot, color="green", label="Force vs Strain")
        ax.set_xlabel("Strain (mm/mm)")
        ax.set_ylabel("Force (N)")
        ax.legend()
else:
    ax.text(
        0.5,
        0.5,
        "Not enough data for strain-force plot",
        ha="center",
        va="center",
        transform=ax.transAxes,
    )
    ax.set_axis_off()

plt.show()
