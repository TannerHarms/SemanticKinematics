
import os
import numpy as np
import pandas as pd
import threading
import cv2
from scipy.interpolate import RBFInterpolator

import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize

from FileMan import fileman as fm
from SAM import SAMutils as samutils
from LGR import lgr as lgr
from LGR.plotting import *
from Calibrate import calibrate as cal


# ----------------------------------------------------------------------- #
# dispatcher function
# ----------------------------------------------------------------------- #

def GenerateVisualizations(parameters):    
    
    # Read in relevant parameters
    output_params = parameters["output_parameters"]
    output_dir = fm.get_test_directory(parameters, "output_directory")
    thresh = output_params["mask_size_threshold"]
    n_proc = output_params["parallel_processors"]
    quality = output_params["JPEG_quality"]
    if quality == "test":
        fast = True
    else:
        fast = False
    
    # Load in all of the necessary data.
    print("Loading necessary data for visualizations.")
    # Get directories
    det_dir = fm.get_test_directory(parameters, "detection_directory")
    trk_dir = fm.get_test_directory(parameters, "tracking_directory")
    reg_dir = fm.get_test_directory(parameters, "lgr_directory")
    out_dir = fm.get_test_directory(parameters, "output_directory")
    
    # Get data paths
    data_name = os.path.splitext(parameters["file_structure"]["data_name"])[0]
    detection_data_path = os.path.join(det_dir, f"{data_name}_detections.nc")
    tracking_data_path = os.path.join(trk_dir, f"{data_name}_trajectories.nc")
    regression_data_path = os.path.join(reg_dir, f"{data_name}_lgr.nc")
    
    # Get necessary data   
    frames, _, _ = fm.load_detections(detection_data_path)
    sensor_trajectories, _ = fm.load_trajectories(tracking_data_path)
    df = fm.load_regression(regression_data_path)
    
    # flip trajectory x and y for plotting purposes
    # for p in sensor_trajectories:
    #     p.pos[:,[0, 1]] = p.pos[:,[1, 0]]
    
    # create the dataframe on the sensor space with world space-computed metrics
    metrics_list = parameters["lgr_parameters"]["regression_parameters"]["metrics_list"]
    kNN = parameters["lgr_parameters"]["regression_parameters"]["kNN"]
    t_range = parameters["lgr_parameters"]["regression_parameters"]["flow_time_domain"]
    df_sensor = lgr.generateDF(sensor_trajectories, kNN, t_range=None)  # Use no t_range, b/c using sensor traj.
    metrics = ['KNN', 'relF', 'L']
    for string in metrics_list:
        metrics.append(string)
    for met in metrics:
        df_sensor[met] = df[met]
    data = [(frames[i, ...]) for i in range(frames.shape[0]-1)]
    df_sensor['image'] = data
        
    # Create folders for the data:
    for met in metrics_list:
        met_path = os.path.join(out_dir, met)
        if not os.path.exists(met_path):
            os.mkdir(met_path)
    
    # initialize SAM
    print("Initializing SAM.")
    SAM_model_path = output_params["sam_model_path"]
    model_type = output_params["sam_model_type"]
    if not fast:
        sam = samutils.initialize_sam(SAM_model_path, model_type)
    else:
        sam = None
    
    # Establish plotting parameters:
    colormaps, clims = prepare_colormaps(metrics_list, output_params, df_sensor)
    
    # Determine whether or not to plot the interpolated velocity fields
    if 'interpolation_parameters' in output_params:
        # get interp parametes
        interp_params = output_params['interpolation_parameters']
        
        # get flow mask from its file.
        if 'flow_mask' in output_params:
            flow_mask = cv2.imread(output_params['flow_mask'], 0)
        else:
            flow_mask = 255 * np.ones_like(df_sensor.loc[0, 'image'], dtype=np.uint8)
            
        # get the parameters for the field interpolation
        field_info = {
            'parameters': parameters,
            'interp_parameters': interp_params,
            'mask':flow_mask
        }
    else:
        field_info = None
    
    # Process frames without multi-threading for testing.
    frame_idx = list(range(len(frames)-1))
    for fidx in frame_idx:
        print(f"Processing frame {fidx} of {len(frames)-1}")
        process_frame(out_dir, df_sensor, sam, metrics_list, colormaps, clims,
                    thresh=thresh, frames=[fidx], field_info=field_info,
                    jpeg_quality=quality, fast=fast)


    
    # # Process frames using multi-threading.   
    # frame_idx = list(range(len(frames)-1))
    # while len(frame_idx) > 0:
    #     if len(frame_idx) > n_proc:
    #         removed_frames = frame_idx[:n_proc]
    #         frame_idx = frame_idx[n_proc:]
    #     else:
    #         removed_frames = frame_idx
        
    #     # Create a thread for each frame
    #     threads = []
    #     for fidx in removed_frames:
    #         t = threading.Thread(target=process_frame_wrapper, 
    #                             args=(out_dir, df_sensor, sam, metrics_list, colormaps, clims),
    #                             kwargs={'thresh': thresh, 'frames': [fidx], 'field_info': field_info,
    #                                     'jpeg_quality': quality, 'fast':fast})
    #         threads.append(t)
            
    #     # Start all the threads
    #     for t in threads:
    #         t.start()
            
    #     # Wait for all the threads to finish
    #     for t in threads:
    #         t.join()

def process_frame_wrapper(out_dir, df_sensor, sam, metrics_list, colormaps, clims,**kwargs):
    try:
        process_frame(out_dir, df_sensor, sam, metrics_list, colormaps, clims,
                      thresh=kwargs['thresh'], frames=kwargs['frames'], field_info=kwargs['field_info'],
                      jpeg_quality=kwargs['jpeg_quality'], fast=kwargs['fast'])
    except Exception as e:
        print(f"Error processing frame {kwargs['frames']}: {e}")


# ----------------------------------------------------------------------- #
# helper functions
# ----------------------------------------------------------------------- #

# A function for plotting masks onto the image.
def identify_masks(df_sensor, sam, frame, thresh=1000):
    vort_valid = np.where(~np.isnan(df_sensor.loc[frame, 'vorticity'].squeeze()) == 1)[0]
    lag_valid = np.where(~np.isnan(df_sensor.loc[frame, 'ftle'].squeeze()) == 1)[0]
    idxs = np.union1d(vort_valid, lag_valid)

    particles_in_frame = df_sensor.loc[frame, 'positions'][idxs]
    # metric_list = np.squeeze(df_sensor.loc[frame, metric][idxs])

    # set the new image
    image = df_sensor.loc[frame, 'image']
    im = np.copy(image)

    # Set the predictor for the image
    print(f"Frame {frame}: initializing predictor.")
    predictor = samutils.set_predictor_for_image(sam, im)

    # identify all of the masks using sam
    masks = dict()
    for i in range(len(particles_in_frame)):

        # Display update
        # if i % 50 == 0:
        #     print(f'Image {frame}: Particle {i} of {len(particles_in_frame)}.')

        # Identify the mask
        mask, score = samutils.predict_mask(predictor, np.array([particles_in_frame[i]]),
                                   foreground_indicator=np.array([1]),
                                   multioutput=False)

        # Quality control
        if np.sum(mask) > thresh:
            continue

        # get the mask indices for efficient storage.
        mask_indices = np.where(mask.squeeze())

        # map the particle index to the mask.
        masks[idxs[i]] = mask_indices
        
    df_sensor.at[frame, 'masks'] = masks
    return masks


# set the color scheme using colormap
def get_color(x, colormap, clim):
    # Create colormap object
    cmap = plt.get_cmap(colormap)

    # Normalize input scalar value
    norm = Normalize(vmin=clim[0], vmax=clim[1])
    x_norm = norm(x)

    # Map normalized scalar value to RGB color
    color = cmap(x_norm)

    return np.array(color) * 255


# Plotting the masks onto the original images.
def plot_masks(df_sensor, frame, metrics, colormaps, clims, field_info=None, fast=False):

    masked_images = []

    # darken the image a bit
    darkness = 0.75

    for i, met in enumerate(metrics):
        # print(f'Image {frame}: plotting image {i}')
        # make a copy of the frame
        im = (np.copy(df_sensor.loc[frame, 'image']) * darkness).astype(np.uint8)        

        # get the valid indices for computation
        try:
            valid_idxs = np.where(~np.isnan(df_sensor.loc[frame, met].squeeze()) == 1)[0]
        except:
            continue
        met_list = np.squeeze(df_sensor.loc[frame, met][valid_idxs])
        
        # Interpolate the metric values to the each of the pixel values on the image:
        if field_info is not None:
            print(f"interpolating frame {frame} for metric {met}")
            im = interpolate_metric_field(im, df_sensor, frame, met, field_info, colormaps[i], clims[i])

        if fast:
            # Plot circles on top of the particle locations.
            for j, v in enumerate(valid_idxs):
                pos = df_sensor.loc[frame, 'positions'][v].astype(int)
                radius = 5
                thickness = 3
                col = get_color(met_list[j], colormaps[i], clims[i])[:3]
                im = cv2.circle(im, tuple(pos), radius, col, thickness)
        
        else:
            # generate a mask template
            mask = np.zeros_like(im[:, :, 1])
            for j, v in enumerate(valid_idxs):
                
                # if j % 50 == 0:
                #     print(f'Image {frame}: mask {j} out of {len(valid_idxs)}')
                # regenerate the mask which is stored as indices
                mask *= 0
                try:
                    mask[df_sensor.loc[frame, 'masks'][v]] = 255
                except Exception:
                    continue

                # plot the mask onto the image
                col = get_color(met_list[j], colormaps[i], clims[i])[:3]
                im = samutils.show_mask(np.squeeze(mask), im, color=col)
        print(f"storing frame {frame} for metric {met}")
        masked_images.append(im)

    return masked_images


# plot the interpolated velocity fields onto the image
def interpolate_metric_field(im, df_sensor, frame, met, field_info, colormap, clim):
    
    # get the image size
    im_size = im.shape[:2]    
    
    # read in field information
    parameters = field_info['parameters']    
    interp_params = field_info['interp_parameters']
    mask = field_info['mask']
    assert mask.shape == im_size
    
    # get pixel coordinates of all pixels in the image
    x, y = np.meshgrid(np.arange(im_size[1]), np.arange(im_size[0]))
    framepos_sensor = np.column_stack((x.ravel(), y.ravel())).astype(np.float64)
    framepos_world = transform_to_world(framepos_sensor, parameters)
    
    # get the valid indices for computation
    try:
        valid_idxs = np.where(~np.isnan(df_sensor.loc[frame, met].squeeze()) == 1)[0]
    except:
        return im
    met_list = np.squeeze(df_sensor.loc[frame, met][valid_idxs])
    pos_sensor = np.array(df_sensor.loc[frame, 'positions'][valid_idxs])
    pos_world = transform_to_world(pos_sensor, parameters)
    
    # perform RBF interpolation in world space
    field_flat = RBF_interp(pos_world, met_list, framepos_world, interp_params)    
    field = field_flat.reshape(im_size)

    # apply the mask
    field = np.ma.array(field, mask=255-mask)
    
    # applying the colormap
    cmap = plt.get_cmap(colormap)
    norm = Normalize(vmin=clim[0], vmax=clim[1])
    norm(field)
    
    # map the field to the colormap
    mapped = cmap(norm(field))
    mapped8bit = (mapped * 255).astype(np.uint8)
    field_im = mapped8bit[:, :, :3]
    field_im[mapped8bit[...,3] == 0] = im[mapped8bit[...,3] == 0]
    
    # Overlay the images together to get a weighted average
    out = cv2.addWeighted(im, 0.7, field_im, 0.3, 0)
    
    return out
    
    
def RBF_interp(metpos_list, met_list, framepos_list, params):
    '''
    metpos_list: List of particle positions in world space
    met_list: List of metric values at each particle position
    framepos_list: List of pixel positions in world space    
    params: Dictionary of parameters for the RBF interpolation
    '''
    
    # Extract parameters
    kernel = params.get('kernel', 'linear')
    smoothing = params.get('smoothing', 0.01)
    neighbors = params.get('neighbors', None)    
    epsilon = params.get('epsilon', None)
    
    # Create RBF interpolators for each component
    rbf_met = RBFInterpolator(metpos_list, met_list, 
                                kernel=kernel, smoothing=smoothing, 
                                neighbors=neighbors, epsilon=epsilon)
    
    # Interpolate velocity field
    fieldflat = rbf_met(framepos_list)
    
    del rbf_met

    return fieldflat
    
    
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

def transform_to_world(sensor_coordinates, parameters):

    # Check if sensor_coordinates is empty
    if sensor_coordinates.size == 0:
        return None 
    
    # Apply the calibration:
    calib = apply_calibration(parameters)
    
    # Apply to the coordinates
    undistorted = cal.applyCalibration(sensor_coordinates, calib['camera_matrix'],
                                       calib['distortion_coefficients'])
    world_coordinates = cal.applyHomography(undistorted, calib['homography_matrix'],
                                            calib['rotation'], calib['center_translation'])
    
    return world_coordinates   
    
    
    

# Process a frame and save images
def process_frame(save_folder, df_sensor, sam, metrics, colormaps, clims, 
                  thresh=1000, frames='all', jpeg_quality=0.75, field_info=None, fast=False):
     
    # Now, iterate through each of the frames in the df
    if frames == 'all':
        frames = list(range(len(df_sensor.index)-1))
    
    df_sensor['masks'] = None
    for f in frames:
        print(f"Now operating on frame {f}")
        
        # get a string with up to 6 leading zeros
        f_str = "{:06d}".format(f)
        
        if not fast:
            # Process the image using SAM
            identify_masks(df_sensor, sam, f, thresh=thresh)
            
            # Plot the masks onto the image for the various metrics
            ims = plot_masks(df_sensor, f, metrics, colormaps, clims, field_info=field_info)
        else:            
            # Plot Colored dots at the particle location
            ims = plot_masks(df_sensor, f, metrics, colormaps, clims, field_info=field_info, fast=fast)
        
        # save images to the savefolder
        for i, im in enumerate(ims):
            # The image save name
            svname = f"im_{metrics[i]}_{f_str}.png"

            # Set the save path for the image
            svpath = os.path.join(save_folder, metrics[i], svname)

            # Jpeg Quality
            enc_params = [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
              
            print(f"saving image {svname}")
            
            # save the image as a jpeg
            im_rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            cv2.imwrite(svpath, im_rgb)
            
            
# Prepare colormaps for plotting
def prepare_colormaps(metrics_list, parameters, df_sensor):
    
    cmap_names = parameters['colormaps']
    clims = parameters['clims']

    cmaps_update = []
    clims_update = []
    for met, cmap, clim in zip(metrics_list, cmap_names, clims):
        
        # Get the upper and lower range of the metric value as well as standard deviations
        
        all_met = []
        for arr in df_sensor[met].values:
            if isinstance(arr, np.ndarray):
                for val in arr:
                    if not np.isnan(val):
                        all_met.append(val)
        all_met = np.array(all_met)
        
        met_max = np.max(all_met)
        met_min = np.min(all_met)
        met_std = np.std(all_met)
        
        # make sure that there are two entries here.
        assert len(clim) == 2
        if clim[0] is None:
            if met == 'lavd':
                clim[0] = 0
            else:
                clim[0] = met_min + 0.25*met_std

        if clim[1] is None:
            clim[1] = met_max - 0.25*met_std
            
        # pick the color map if they are not specified
        if met == 'lavd':
            cmap = 'gray2cool'
        elif met == 'dra':
            cmap = 'highContrast_b2r_white'
        elif met == 'ftle':
            cmap = 'gray2hot'
        elif met == 'vorticity':
            cmap = 'bwr'
        
        # append to the lists
        cmaps_update.append(cmap)
        clims_update.append(clim)
        
    return cmaps_update, clims_update
        
    
    
    
    