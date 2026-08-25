
#%%

import os, sys, copy
import numpy as np
import json

from collections import deque
from scipy.spatial import KDTree
from scipy.interpolate import interp1d

sys.path.insert(0, 'C:\\Users\\Tanner\\Documents\\Code\\Matlab\\Shear_Layer_Collaboration_Round2\\Code\\ParticleDetectionNetwork\\ParticleDetectionNetwork\\CV4FlowStructures\\src')
from FileMan import fileman as fm
from Trajectory.trajectory import trajectory as tr
from Trajectory.trajectory import SimpleParticle as sp


def print_traj_info(traj_list, name="provided"):
    n_traj = len(traj_list)
    lens = [len(t.pos) for t in traj_list]
    total_len = np.sum(lens)
    mean_len = np.mean(lens)
    std_len = np.std(lens)
    max_len = np.max(lens)
    med_len = np.median(lens)
    print(f"There are {n_traj} trajectories in the {name} data set with {total_len} points.")
    print(f"The mean length is {mean_len} with " + 
          f"standard deviation {std_len} and max length of {max_len}.  The median length is {med_len}.")  
    
    len10  = len([l for l in lens if l >= 10])
    len50  = len([l for l in lens if l >= 50])
    len100 = len([l for l in lens if l >= 100])
    print(f"There are {len10} trajectories >= 10 long, {len50} trajectories >= 50 long, " + 
          f"and {len100} trajectories >= 100 long.")


def sort_trajectories(trajectories):
    return sorted(trajectories, key=lambda t: t.t[0])


def get_unique_times(trajectories):
    unique_values = set()
    for trajectory in trajectories:
        unique_values.update(trajectory.t)
    return sorted(unique_values)


def has_consistent_difference(values):
    if len(values) < 2:
        return True  # A single element or empty list trivially has consistent differences
    
    # Calculate the common difference
    common_difference = values[1] - values[0]
    
    # Check if all consecutive differences are the same
    for i in range(1, len(values) - 1):
        if values[i + 1] - values[i] != common_difference:
            return False
    
    return True


def evaluate_merges(traj, test_trajs, n_steps, polyorder, acc_thresh, dt):
    # Get trajectory positions and times
    pos = traj.pos
    traj_len = len(pos)
    t = np.arange(traj_len)
    x = np.array([p[0] for p in pos])
    y = np.array([p[1] for p in pos])
    
    # Get initial positions of test_trajs, which start n_steps ahead of the last position in traj.
    test_pos0 = [tr.pos[0] for tr in test_trajs]
    if len(test_pos0) == 0:
        return None, None
    
    # Fit a polynomial to the positions of pos
    poly_degree = np.min((polyorder+1, traj_len)) - 1  
    fit_dist = np.min((15, traj_len))
    x_coeffs = np.polyfit(t[-(fit_dist):], x[-(fit_dist):], poly_degree)
    y_coeffs = np.polyfit(t[-(poly_degree+1):], y[-(poly_degree+1):], poly_degree)
    x_poly = np.poly1d(x_coeffs)
    y_poly = np.poly1d(y_coeffs)
    
    # Extrapolate the polynomial n_steps forward
    extrapolated_t = t[-1] + n_steps
    extrapolated_x = np.atleast_1d(x_poly(extrapolated_t))
    extrapolated_y = np.atleast_1d(y_poly(extrapolated_t))
    extrapolated_pos = np.concatenate((extrapolated_x, extrapolated_y))
    
    # Find the 5 nearest neighbors in test_pos0 to the extrapolated position
    kdtree = KDTree(test_pos0)
    k = int(np.min((4,len(test_pos0))))
    _, indices = kdtree.query(extrapolated_pos, k=k)
    
    min_acceleration = float('inf')
    best_idx = -1
    out_traj = None
    
    # For the trajectories at the 5 nearest neighbors, interpolate the space between
    # the end of traj and the beginning of the test traj over n_steps-1 spaces
    if len(test_trajs) == 1:
        indices = [indices]
        
    for idx in indices:
        # Test trajectory data:
        test_traj = test_trajs[idx]
        test_pos = test_traj.pos
        test_t = traj_len + n_steps + np.arange(len(test_pos))
        test_x = np.array([p[0] for p in test_pos])
        test_y = np.array([p[1] for p in test_pos])
        
        # Check velocity feasibility
        vel_new = (test_pos[0] - pos[-1]) / (n_steps * dt)
        avg_len = np.min((6, traj_len))
        vel_old = np.mean(np.diff(pos[-avg_len:], axis=0), axis=0) / dt
        if np.linalg.norm(vel_new - vel_old) > 1 * np.linalg.norm(vel_old):
            continue
        
        # Known data:
        known_times = np.concatenate((t, test_t))
        known_x = np.concatenate((x, test_x))
        known_y = np.concatenate((y, test_y))
        
        # Interpolation times overlapping each trajectory
        interp_times = np.arange(t[-2], test_t[1])
        
        # interpolate positions
        cs_interp_x = interp1d(known_times, known_x, kind='linear')
        cs_interp_y = interp1d(known_times, known_y, kind='linear')
        interp_x = cs_interp_x(interp_times)
        interp_y = cs_interp_y(interp_times)
        interp_pos = np.vstack((interp_x, interp_y)).T
        
        # Calculate acceleration
        velocities = np.gradient(interp_pos, axis=0) / dt
        accelerations = np.gradient(velocities, axis=0) / dt
        max_acceleration = np.max(np.linalg.norm(accelerations, axis=1))
        
        # Pick whichever one has a minimum acceleration
        if max_acceleration < min_acceleration:
            min_acceleration = max_acceleration
            best_idx = idx
            best_pos = interp_pos
            best_traj = test_traj

    
    # Check the acceleration is less than the threshold
    if min_acceleration < acc_thresh:
        # Concatenate times and positions
        total_time = np.array(np.concatenate((traj.t[:-1], 
                                    np.linspace(traj.t[-1], best_traj.t[0], n_steps+1), 
                                    best_traj.t[1:])))

        total_pos = np.array(np.vstack((traj.pos[:-1], 
                            best_pos[1:-1], 
                            best_traj.pos[1:])))
        
        # make an output trajectory
        out_traj = sp(total_pos, total_time)
        
        return out_traj, best_idx
    
    return None, None


def merge_trajectories(traj_list, n_steps, polyorder, acc_threshold, dt):
    if not traj_list:
        return []
    
    # Create a dictionary of trajectories where the keys are the start time.
    traj_dict = dict()
    for t in traj_list:
        if t.t[0] in traj_dict:
            traj_dict[t.t[0]].append(t)
        else:
            traj_dict[t.t[0]] = [t]
            
    # Sort the dictionary by keys
    traj_dict = {key: traj_dict[key] for key in sorted(traj_dict)}
            
    # Get a list of the times stored as keys
    t_vec = get_unique_times(traj_list)
    
    # Empty merged list
    merged = []
    
    c = 0
    # Iterate through all time steps
    for t in traj_dict.keys():
        # Make a queue of the list at t in the dict
        queue = traj_dict[t]
        if c % 50 == 0:
            print(f"t = {t}")
        c += 1
        
        while queue:
            # Remove the first element
            traj = queue.pop(0)
            
            # If the final time is outside of t_vec, add to merged
            if traj.t[-1] > list(traj_dict.keys())[-1]:
                merged.append(traj)
                continue
            
            # Otherwise, look for matching trajectories at future timesteps
            i = t_vec.index(traj.t[-1])  # Index of final time in t_vec
            for n in range(1, n_steps + 1):
                # Validate index range
                if i + n >= len(t_vec):
                    merged.append(traj)
                    break
                
                next_time = t_vec[i + n]
                
                if next_time not in traj_dict:
                    continue
                
                # Evaluate merging of trajectories
                test_trajs = traj_dict[next_time]
                merged_traj, test_idx = evaluate_merges(traj, test_trajs, n, polyorder, acc_threshold, dt)
                
                if merged_traj:
                    # print(f"{n}, merged!")
                    _ = traj_dict[next_time].pop(test_idx)  # remove the second trajectory
                    queue.append(merged_traj)
                    break
                else:
                    if n == n_steps:
                        merged.append(traj)
    
    return merged   


# Testing
if __name__ == "__main__":
    
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    from LGR.plotting import *

    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.size"] = 12
    
    # Specify Parameters
    name = 'ST_ImpStop_100mmps_Tracers_SS_Run02_100Hz_compressed_parameters_test.json'
    # parameters_folder = r'E:\Data\SurfaceTracers\ShortTestVideos'
    parameters_folder = r'E:\Data\SurfaceTracers\100Hz'
    # parameters_folder = r'E:\Data\SurfaceTracers\ShortTestVideos\ST_ImpStop_100mmps_Tracers_AS_Run00_50Hz_100frames_compressed_v0'
    # name = '2024-04-10_TurtlePonds_35mmLens_parameters_FT2sec.json'
    # parameters_folder = r'E:\Data\TurtlePonds\24-04-10\35mmLens\video\2024-04-10_TurtlePonds_35mmLens\Finally_Correct_Calibration\simple_correlation_v0'
    
    # Read in a parameters file (input)
    parameters_file = parameters_folder + f'\{name}'
    with open(parameters_file, 'r') as f:
        parameters = json.load(f)
    
    # load in the stored trajectories
    print("loading trajectories...")
    trk_dir = fm.get_test_directory(parameters, "tracking_directory")
    data_name = os.path.splitext(parameters["file_structure"]["data_name"])[0]
    trajectory_data_path = os.path.join(trk_dir, f"{data_name}_trajectories.nc")
    trajectory_tuple = fm.load_trajectories(trajectory_data_path)  
    world_tracks = trajectory_tuple[1]
    sensor_tracks = trajectory_tuple[0]
    print("done")
    
    # display baseline trajectories
    print_traj_info(sensor_tracks)
    
    #%%
    # Test merging:
    polyorder = 3
    n_steps = 10
    acc_thresh = 30000
    dt = 1/50
    merged_tracks = merge_trajectories(sensor_tracks, n_steps, polyorder, acc_thresh, dt)
    
    #%%
    # smoothing
    smoothing_params = {
        "median_filter" : 5,
        "gaussian_filter" : 10
    }
    for t in merged_tracks:
        t.smooth(smoothing_params)
    
    # display new trajectories
    print_traj_info(merged_tracks, "merged")
    
    #%%
    # Test plotting
    # plot of certain lengths
    n = 50
    traj_n = [t for t in merged_tracks if len(t.pos) >= n]
    cmap = plt.get_cmap('coolwarm')
    max_len = max(max(t.t) for t in merged_tracks)
    
    fig, ax = plt.subplots(figsize=[10,10])
    for t in traj_n:
        col_vec = [cmap(v/max_len) for v in t.t]
        sc = ax.scatter(np.array(t.pos)[:,0], -np.array(t.pos)[:,1], c=col_vec, s=1.5)
    ax.set_xlabel('x position (m)')
    ax.set_ylabel('y position (m)')
    
    sm = ScalarMappable(cmap=cmap)
    sm.set_array([])
    
    # Create divider for the existing axes instance
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)

    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label(r'$\frac{t-t_0}{t_{max}-t_0}$', fontsize=14)  # Set colorbar title here
    
    ax.axis("scaled")
    fig.tight_layout()
    # fig.savefig("TurtlePondTrajectories.png", transparent=True, dpi=800)
    fig.show()
# %%
