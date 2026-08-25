'''
Test the results for a given parameter set.
'''


#%%
import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
import cv2
from matplotlib.cm import ScalarMappable
from mpl_toolkits.axes_grid1 import make_axes_locatable

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 12
plt.rc('mathtext', fontset='custom', rm='Times New Roman')

dir_path = os.path.dirname(os.path.realpath(__file__))
os.chdir(dir_path)
sys.path.append(dir_path)

import Detect.detect as det
import Track.track as trk
import LGR.lgr as lgr
from LGR.plotting import *
import Viz.viz as viz
import Calibrate.calibrate as cal
import FileMan.fileman as fm
from Track.simple_correlation import apply_calibration
from SAM.SAMutils import show_mask


# ------------------------------------------------------------------- #
#%%
# User Inputs

# Parameter file location
name = 'AllDebris_short_parameters_test01.json'
parameters_folder = r'C:\Users\Tanner\Desktop\TestVideos\AllDebris_short_v1'
# parameters_folder = r'I:\SurfaceTracerData\TannerHarms_SurfaceTracerCharacterization\Analyses\ImpulsivelyStoppedAirfoil\100mmps\Debris_AS\LGR'

# Quantities to analyze
analyze_detections = True
analyze_trajectories = False
analyze_lgr = False
save_figs = False

# ------------------------------------------------------------------- #
#%%
# Read in a parameters file (input)
parameters_file = parameters_folder + f'\{name}'
with open(parameters_file, 'r') as f:
    parameters = json.load(f)
    

# ------------------------------------------------------------------- #
#%%
# Analyze detections if specified. 

if analyze_detections:
    
    # load in the stored detection data.
    det_dir = fm.get_test_directory(parameters, "detection_directory")
    data_name = os.path.splitext(parameters["file_structure"]["data_name"])[0]
    detect_data_path = os.path.join(det_dir, f"{data_name}_detections.nc")
    data = fm.load_detections(detect_data_path)
    
    # plot some random sample frames (3-by-3)
    n_cells = 3
    n_frames = data[0].shape[0]
    choice = np.random.choice(n_frames, size=n_cells**2)
    # choice = list(range(0,9))
    nx = data[0].shape[2]
    ny = data[0].shape[1]
    
    # # create a white image the size of 3 by 3 images.
    # pad = 10
    # plot_im = (np.max(data[1]) + 1) * np.ones((n_cells*ny + (n_cells-1)*pad, n_cells*nx + (n_cells-1)*pad), dtype=int)
    # c = 0
    # for i in range(n_cells):
    #     for j in range(n_cells):
    #         y0 = ny * i + pad * i
    #         x0 = nx * j + pad * j
    #         y1 = y0 + ny
    #         x1 = x0 + nx
    #         plot_im[y0:y1, x0:x1] = data[1][choice[c]]
    #         c += 1
    
    # # Plot the image
    # plt.imshow(plot_im)
    
    frame = 50
    im = data[0][frame].squeeze()
    n_masks = np.max(data[1][frame])
    for i in range(1,n_masks+1):
        mask = data[1][frame] == i
        im = show_mask(mask, im, color='random')
    
    fig, ax = plt.subplots()
    ax.imshow(im)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)

    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.tight_layout()
    if save_figs:
        fldr = r'C:\Users\Tanner\Desktop\TestVideos\FIGS'
        plt.savefig(os.path.join(fldr,"AllDebris_TestDetections.png"), dpi=500, bbox_inches='tight', pad_inches=0)
    plt.show()


# ------------------------------------------------------------------- #
#%%
# Analyze trajectories if specified. 

if analyze_trajectories:
    
    # load in the stored trajectories
    print("loading trajectories...")
    trk_dir = fm.get_test_directory(parameters, "tracking_directory")
    data_name = os.path.splitext(parameters["file_structure"]["data_name"])[0]
    trajectory_data_path = os.path.join(trk_dir, f"{data_name}_trajectories.nc")
    trajectory_tuple = fm.load_trajectories(trajectory_data_path)  
    world_tracks = trajectory_tuple[1]
    sensor_tracks = trajectory_tuple[0]
    print("done")
    
    # print trajectory set statistics:
    n_traj = len(world_tracks)
    lens = [len(t.pos) for t in world_tracks]
    mean_len = np.mean(lens)
    std_len = np.std(lens)
    max_len = np.max(lens)
    med_len = np.median(lens)
    print(f"There are {n_traj} trajectories in this data set.  The mean length is {mean_len} with " + 
          f"standard deviation {std_len} and max length of {max_len}.  The median length is {med_len}.")
    
    # plot a histogram of the trajectory lengths
    # plt.hist(lens, bins=range(min(lens), max(lens) + 2), align='left', color='green', edgecolor='black')
    # plt.show()
    len10  = len([l for l in lens if l >= 10])
    len50  = len([l for l in lens if l >= 50])
    len100 = len([l for l in lens if l >= 100])
    print(f"There are {len10} trajectories >= 10 long, {len50} trajectories >= 50 long, " + 
          f"and {len100} trajectories >= 100 long.")
    
    # plot of certain lengths
    n = 10
    traj_n = [t for t in world_tracks if len(t.pos) >= n]
    cmap = plt.get_cmap('coolwarm')
    max_len = max(max(t.t) for t in world_tracks)
    
    fig, ax = plt.subplots(figsize=[10,10])
    for t in traj_n:
        col_vec = [cmap(v/max_len) for v in t.t]
        sc = ax.scatter(t.pos[:,0], -t.pos[:,1], c=col_vec, s=1.5)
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
    if save_figs:
        fig.savefig("TestTrajectoriesBasic.png", transparent=True, dpi=800)
    fig.show()
    

# ------------------------------------------------------------------- #
#%%
# Analyze lgr if specified. 

def apply_calibration(parameters):
    # Load the calibration from parameters
    calibration = cal.readCalibration(parameters)
    
    # Store as variables
    calib = {
        'camera_matrix': calibration[0],
        'distortion_coefficients': calibration[1],
        'homography_matrix': calibration[2],
        'rotation': calibration[3],
        'center_translation': calibration[4]
    }
    
    return calib

def transform_mask_to_world(flow_mask, parameters):

    # Transform all of the non-masked pixels to world coordinates
    y, x = np.where(flow_mask != 0)
    sensor_coordinates = np.column_stack((x, y)).astype(np.float64)
    
    # Check if sensor_coordinates is empty
    if sensor_coordinates.size == 0:
        print("Flow mask is zero everywhere.")
        return None 
    
    # Apply the calibration:
    calib = apply_calibration(parameters)
    
    # Apply to the coordinates
    undistorted = cal.applyCalibration(sensor_coordinates, calib['camera_matrix'],
                                       calib['distortion_coefficients'])
    world_coordinates = cal.applyHomography(undistorted, calib['homography_matrix'],
                                            calib['rotation'], calib['center_translation'])
    
    return world_coordinates


def plot_transformed_scene(ax, bounds_dict):
    
    bd = bounds_dict
    gray = (0.8, 0.8, 0.8, 1)
    
    # make the background gray
    ax.set_facecolor(gray)
    
    # Make the inner portion of the mask white
    ax.scatter(bd['mask_in'][:,0], -bd['mask_in'][:,1], c='white', s=1)
    
    # Plot the edge of the mask
    if bd['mask_edge'] is not None:
        ax.scatter(bd['mask_edge'][:,0], -bd['mask_edge'][:,1], c='black', s=0.25)
    
    # Plot the boundaries of the frame
    ax.scatter(bd['frame_edge'][:,0], -bd['frame_edge'][:,1], c='black', s=0.5)
    


if analyze_lgr:
    # load in the stored LGR dataframe
    print("loading LGR results...")
    reg_dir = fm.get_test_directory(parameters, "lgr_directory")
    data_name = os.path.splitext(parameters["file_structure"]["data_name"])[0]
    regression_data_path = os.path.join(reg_dir, f"{data_name}_lgr.nc")
    df = fm.load_regression(regression_data_path)
    
    # Load trajectories to add to the figure:
    print("loading trajectories...")
    trk_dir = fm.get_test_directory(parameters, "tracking_directory")
    trajectory_data_path = os.path.join(trk_dir, f"{data_name}_trajectories.nc")
    trajectory_tuple = fm.load_trajectories(trajectory_data_path)  
    world_tracks = trajectory_tuple[1]
    sensor_tracks = trajectory_tuple[0]
    print("done.")
    
    #%%    
    # Load in a mask file and and transform to world coordinates
    mask_file = None
    # mask_file = r"E:\Data\TurtlePonds\24-04-10\35mmLens\FlowMask.png"
    # mask_file = r"E:\Data\TurtlePonds\23-12-06\TopPool\FlowMask_TPdata_TopPool.png"
    if mask_file is not None:
        flow_mask = cv2.imread(mask_file, 0)
    else:
        flow_mask = 255 * np.ones((1200,1920), dtype=np.uint8)
    
    # Get the mask coordinates in the plane of the flow
    mask_out_coords = transform_mask_to_world(255-flow_mask, parameters)
    mask_in_coords = transform_mask_to_world(flow_mask, parameters)
    _, binary = cv2.threshold(flow_mask,1,255, cv2.THRESH_BINARY)
    edges = cv2.Canny(binary, 100, 200)
    edge_coords = transform_mask_to_world(edges, parameters)

    # Get the image edge coordinates in the plane of the flow
    h, w = flow_mask.shape
    bounds_im = np.zeros((h,w))
    bounds_im[0,:] = 255
    bounds_im[-1,:] = 255
    bounds_im[:,0] = 255
    bounds_im[:,-1] = 255
    world_bounds = transform_mask_to_world(bounds_im, parameters)
    
    # Combine edges into a dictionary:
    bounds_dict = {
        'mask_out': mask_out_coords,
        'mask_in': mask_in_coords,
        'mask_edge': edge_coords,
        'frame_edge': world_bounds
    }
    
    
    

    #%%
    # Figure 1: Trajectories
    
    # Create a figure
    fig, ax = plt.subplots(1,1, figsize=[10, 6])
    cmap_traj = plt.get_cmap('viridis')
    
    # Plot the mask and distortion
    plot_transformed_scene(ax, bounds_dict)
    
    # Plot trajectories of length n
    n = 25
    traj_n = [t for t in world_tracks if len(t.pos) >= n]
    max_len = max(max(t.t) for t in world_tracks)
    for t in traj_n:
        col_vec = [cmap_traj(v/max_len) for v in t.t]
        sc = ax.scatter(t.pos[:,0], -t.pos[:,1], c=col_vec, s=0.5)
    ax.set_ylabel('y position (m)', fontsize=16)
    ax.set_xlabel('x position (m)', fontsize=16)
    sm = ScalarMappable(cmap=cmap_traj)
    sm.set_array([])
    divider = make_axes_locatable(ax)
    cax0 = divider.append_axes("right", size="3%", pad=0.05)
    cbar = fig.colorbar(sm, cax=cax0)
    cbar.set_label(r'$\frac{t-t_0}{t_{max}-t_0}$', 
                   fontsize=24,
                   fontdict={'family': 'Times New Roman',
                             'size': 24})  
    
    ax.axis("scaled")
    fig.tight_layout()
    fig.set_facecolor('none')
    if save_figs:
        fig.savefig("TestTrajectories.png", dpi=450)
    fig.show()
    
    #%%
    # Get metrics in the world frame at a snapshot
    frame = 10
    fields = ['vorticity', 'ftle', 'lavd', 'dra', 'L', 'ftq']
    
    vort = df.loc[frame, fields[0]]   # vort
    ftle = df.loc[frame, fields[1]]   # FTLE
    lavd = df.loc[frame, fields[2]]   # LAVD
    dra = df.loc[frame, fields[3]]   # DRA
    Ls = df.loc[frame, fields[4]]      # gradV
    ftq = df.loc[frame, fields[5]]   # ftQ
   
    # Set the color maps
    cmap_vort = 'RdBu_r'
    cmap_vort_dev = 'gray2blue'
    cmap_ftle = 'gray2hot'
    cmap_tism = 'gray2hot'
    cmap_lavd = 'gray2cool'
    cmap_dra = 'highContrast_b2r_white'
    cmap_Q = 'red2gray2blue'
    cmap_ftq = 'highContrast_b2r_white'
    
    # Create a figure with subplots
    fig, axs = plt.subplots(4, 2, figsize=[12,9.5])
    
    # Plot vorticity:
    plot_transformed_scene(axs[0,0], bounds_dict)
    valid_idx = ~np.isnan(vort)
    vort = vort[valid_idx]
    clim = [-np.max(np.abs(vort)), np.max(np.abs(vort))]
    positions = df.loc[frame, 'positions'][valid_idx]
    x = positions[:,0]
    y = -positions[:,1]
    sc1 = axs[0,0].scatter(x, y, c=vort, cmap=cmap_vort, s=40, edgecolors='black', linewidths=0.5,
                           vmin=clim[0], vmax=clim[1])
    axs[0,0].set_ylabel('y position (m)', fontsize=16)
    divider = make_axes_locatable(axs[0,0])
    cax1 = divider.append_axes("right", size="5%", pad=0.05)
    cbar1 = fig.colorbar(sc1, cax=cax1)
    cbar1.set_label(r'$\omega_z$', fontsize=16)   

    # Vorticity Deviation:
    plot_transformed_scene(axs[0,1], bounds_dict)
    vort_dev = np.abs(vort - np.mean(vort))
    clim = [0, np.max(vort_dev)]
    positions = df.loc[frame, 'positions'][valid_idx]
    x = positions[:,0]
    y = -positions[:,1]
    sc2 = axs[0,1].scatter(x, y, c=vort_dev, cmap=cmap_vort_dev, s=40, edgecolors='black', linewidths=0.5,
                           vmin=clim[0], vmax=clim[1])
    divider = make_axes_locatable(axs[0,1])
    cax2 = divider.append_axes("right", size="5%", pad=0.05)
    cbar2 = fig.colorbar(sc2, cax=cax2)
    cbar2.set_label(r'$|\omega_z - \overline{\omega_z}|$', fontsize=16)  
    
    # FTLE
    plot_transformed_scene(axs[1,0], bounds_dict)
    valid_idx = ~np.isnan(ftle)
    ftle = ftle[valid_idx]
    clim = [0, np.max(ftle)]
    positions = df.loc[frame, 'positions'][valid_idx]
    x = positions[:,0]
    y = -positions[:,1]
    sc3 = axs[1,0].scatter(x, y, c=ftle, cmap=cmap_ftle, s=40, edgecolors='black', linewidths=0.5,
                           vmin=clim[0], vmax=clim[1])
    axs[1,0].set_ylabel('y position (m)', fontsize=16)
    divider = make_axes_locatable(axs[1,0])
    cax3 = divider.append_axes("right", size="5%", pad=0.05)
    cbar3 = fig.colorbar(sc3, cax=cax3)
    cbar3.set_label(r'FTLE', fontsize=16)  
    
    # Field 3:
    plot_transformed_scene(axs[1,1], bounds_dict)
    valid_idx = ~np.isnan(ftq)
    tism = 1/np.sqrt(2)*(lavd[valid_idx]) - ftq[valid_idx]
    clim = [0, np.max(tism)]
    positions = df.loc[frame, 'positions'][valid_idx]
    x = positions[:,0]
    y = -positions[:,1]
    sc4 = axs[1,1].scatter(x, y, c=tism, cmap=cmap_tism, s=40, edgecolors='black', linewidths=0.5,
                           vmin=clim[0], vmax=clim[1])
    divider = make_axes_locatable(axs[1,1])
    cax4 = divider.append_axes("right", size="5%", pad=0.05)
    cbar4 = fig.colorbar(sc4, cax=cax4)
    cbar4.set_label(r'TISM', fontsize=16)  
    
    # LAVD
    plot_transformed_scene(axs[2,0], bounds_dict)
    valid_idx = ~np.isnan(lavd)
    lavd = lavd[valid_idx]
    clim = [0,4]#[0, np.max(lavd)]
    positions = df.loc[frame, 'positions'][valid_idx]
    x = positions[:,0]
    y = -positions[:,1]
    sc5 = axs[2,0].scatter(x, y, c=lavd, cmap=cmap_lavd, s=40, edgecolors='black', linewidths=0.5,
                           vmin=clim[0], vmax=clim[1])
    axs[2,0].set_ylabel('y position (m)', fontsize=16)
    divider = make_axes_locatable(axs[2,0])
    cax5 = divider.append_axes("right", size="5%", pad=0.05)
    cbar5 = fig.colorbar(sc5, cax=cax5)
    cbar5.set_label(r'LAVD', fontsize=16)  
    
    # DRA
    plot_transformed_scene(axs[2,1], bounds_dict)
    valid_idx = ~np.isnan(dra)
    dra = dra[valid_idx]
    clim = [-np.max(np.abs(dra)), np.max(np.abs(dra))]
    positions = df.loc[frame, 'positions'][valid_idx]
    x = positions[:,0]
    y = -positions[:,1]
    sc6 = axs[2,1].scatter(x, y, c=dra, cmap=cmap_dra, s=40, edgecolors='black', linewidths=0.5,
                           vmin=clim[0], vmax=clim[1])
    divider = make_axes_locatable(axs[2,1])
    cax6 = divider.append_axes("right", size="5%", pad=0.05)
    cbar6 = fig.colorbar(sc6, cax=cax6)
    cbar6.set_label(r'DRA', fontsize=16)  
    
    # Q
    plot_transformed_scene(axs[3,0], bounds_dict)
    valid_idx = ~np.isnan(df.loc[frame, fields[0]])
    Ls_val = Ls[:,:,valid_idx]
    Q = []
    for i in range(Ls_val.shape[2]):
        W = 1/2 * (Ls_val[:,:,i]-Ls_val[:,:,i].T)
        D = 1/2 * (Ls_val[:,:,i]+Ls_val[:,:,i].T)
        Q.append(1/2 * (np.linalg.norm(W)**2 - np.linalg.norm(D)**2))
    clim = [np.min(Q), np.max(Q)]
    red2gray2blue = stitchColormaps([clim[0], clim[1]],"gray2red_r","gray2blue",0)
    positions = df.loc[frame, 'positions'][~np.isnan(df.loc[frame, fields[0]])]
    x = positions[:,0]
    y = -positions[:,1]
    sc7 = axs[3,0].scatter(x, y, c=Q, cmap=red2gray2blue, s=40, edgecolors='black', linewidths=0.5,
                           vmin=clim[0], vmax=clim[1])
    axs[3,0].set_xlabel('x position (m)', fontsize=16)
    axs[3,0].set_ylabel('y position (m)', fontsize=16)
    divider = make_axes_locatable(axs[3,0])
    cax7 = divider.append_axes("right", size="5%", pad=0.05)
    cbar7 = fig.colorbar(sc7, cax=cax7)
    cbar7.set_label(r'$Q$', fontsize=16)  
    
    # ftQ
    plot_transformed_scene(axs[3,1], bounds_dict)
    valid_idx = ~np.isnan(ftq)
    ftq = ftq[valid_idx]
    clim = [np.min(ftq), np.max(ftq)]
    # cmap_ftq = stitchColormaps([-0.3, 0.15],"gray2hot_r","gray2cool",0)
    cmap_ftq = stitchColormaps([clim[0], clim[1]],"Reds_r","Blues",0)
    positions = df.loc[frame, 'positions'][valid_idx]
    x = positions[:,0]
    y = -positions[:,1]
    sc8 = axs[3,1].scatter(x, y, c=ftq, cmap=cmap_ftq, s=40, edgecolors='black', linewidths=0.5,
                           vmin=clim[0], vmax=clim[1])
    axs[3,1].set_xlabel('x position (m)', fontsize=16)
    divider = make_axes_locatable(axs[3,1])
    cax8 = divider.append_axes("right", size="5%", pad=0.05)
    cbar8 = fig.colorbar(sc8, cax=cax8)
    cbar8.set_label(r'Kinematic Action', fontsize=16) 
    
    # Scale the axes
    # letters = [['(a)', '(b)'],['(c)', '(d)'],['(e)', '(f)'],['(g)', '(h)']]
    letters = [['', ''],['', ''],['', ''],['', '']]
    for i in range(4):
        for j in range(2):
            # axs[i,j].set_xlim(-1,1)
            # axs[i,j].set_ylim(-0.4,0.5)
            axs[i,j].set_aspect('equal', adjustable='box')
            if i != 3:
                axs[i,j].set_xticklabels([])
            if j != 0:
                axs[i,j].set_yticklabels([])
            axs[i, j].text(
                0.09, 0.95, letters[i][j],  # Relative coordinates (0.95, 0.95) near the top-right corner
                transform=axs[i, j].transAxes,  # Use relative coordinates
                horizontalalignment='right',
                verticalalignment='top',
                fontsize='x-large',
                fontname='Times New Roman',
                color='black'
                # Uncomment the following lines if you want a bounding box around the text
                # bbox=dict(
                #     facecolor='white',  # Background color of the box
                #     alpha=0.7,          # Transparency level (0: fully transparent, 1: fully opaque)
                #     edgecolor='black',  # Edge color of the box
                #     boxstyle='round,pad=0.1'  # Box style and padding
                # )
            )
            
    fig.tight_layout()
    fig.set_facecolor('none')
    if save_figs:   
        fig.savefig("TestLGR.png", dpi=450)
    fig.show()

    
# %%
