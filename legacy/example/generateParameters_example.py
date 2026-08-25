
import json
import os
import math


##################################################
# User input parameters

# Input the directory and video file name.
base_directory = r'example'
data_name = '00_NOAHSplitFlow_AllDebris_short.avi' 
parameters_id = 'example'

# Create a dictionary to store file information
file_structure = {
    'base_directory': base_directory,
    'data_name': data_name,
    'parameters_id': parameters_id 
}

# remove video suffix
base_name, extension = os.path.splitext(data_name)

file_structure['detection_directory'] = base_name

##################################################
# Recording parameters

# Video meta-data
video_metadata = {
    'frame_rate': 60,
    'aperture': None,
    'exposure_time': None,
    'focal_length': '35mm',
    'lens_model': None,
    'camera_model': 'Blackfly S USB3'
}

# Camera Calibration
camera_calibration_parameters = {
    'calibration_path': None,
    'camera_matrix': [[1196.4942424297217, 0.0, 952.4251135113636],
                [0.0, 1195.976043467032, 566.7364874505822],
                [0.0, 0.0, 1.0]],    # Leave as None if not an intrinsic calibration
    'distortion_coefficients': [-0.25767585907232027, 0.12502300873470562, 0.00018014826704996646, 0],
    'homography_matrix':   [[4.882208371558268e-06, -0.00033382507036761185, 0.27418467518604783],
                [0.0003154862703884696, -2.9843139302647612e-05, -0.23995335126171358],
                [-6.103568333457415e-06, 0.0001567227333210663, 1.0]],
    'center_translation': [0.2735, -0.24],
    'rotation':  [[0,-1],[1,0]]
}

# combine
recording_parameters = {
    'video_metadata': video_metadata,
    'camera_calibration_parameters': camera_calibration_parameters
}

##################################################
# Detection parameters

# Detection Model
detection_model_parameters = {
    'architecture': 'Mask-RCNN',
    'model_id': 'model01_LabDebris',
    'model_path': r'models\detection\model01_LabDebris\model_LabDebris_ResNet50BB_100Epochs.pth',
    'model_weights_path': r'models\detection\model01_LabDebris\model_weights_LabDebris_ResNet50BB_100Epochs.pth',
    'tags': None,
    'device': 'gpu',
}

# Image Tiling
tiling_parameters = {
    'pix_x': 400,
    'pix_y': 400,
    'overlap': 0.2,
}

# Detection Thresholds
detection_thresholds = {
    'objectness_threshold': 0.8,
    'mask_pixel_threshold': 175
}

# Combine
detection_parameters = {
    'detection_model_parameters': detection_model_parameters,
    'tiling_parameters': tiling_parameters,
    'detection_thresholds': detection_thresholds
}

# detection folder name
tracking_fldr_name = (
    f"{detection_model_parameters['architecture']}_"
    f"{detection_model_parameters['model_id']}_"
    f"tiling{tiling_parameters['pix_x']}x{tiling_parameters['pix_y']}"
)

# Add a folder to the file structure.
file_structure['tracking_directory'] = tracking_fldr_name

##################################################
# Particle Tracking parameters

# The method used
tracking_method = 'simple_correlation'

# Parameters used as inputs for the given method.  (cross correlation as example here)
method_parameters = {
    'bbox_crop_x': 0,
    'bbox_crop_y': 0,
    'search_added_pix': 75,
    'xcorr_iterations': 1,
    'velocity_threshold': 2000,
    'acceleration_threshold': 15000,
    'xcorr_coef_threshold': 0.95,
    'nearness_threshold': 50
}

smoothing_parameters = {
    'median_filter': 5,
    'gaussian_filter': 10
}

merge_parameters = {
    'merge': True,
    'n_steps': 6,
    'polynomial_order': 3,
    'acc_threshold': 10000
}

# combine
tracking_parameters = {
    'min_track_length' : 3,
    'tracking_method': tracking_method,
    'method_parameters': method_parameters,
    'smoothing_parameters': smoothing_parameters,
    'merge_parameters': merge_parameters
}


# detection folder name
lgr_fldr_name = f"{tracking_method}"

# Add a folder to the file structure.
file_structure['lgr_directory'] = lgr_fldr_name


##################################################
# Lagrangian Gradient Regression parameters

# General regresion Parameters
regression_parameters = {
    'flow_time_domain': [0., 2.],
    'analysis_increment': 1,
    'kNN': 15,
    'regression_type': "radialGaussian",  # None or radialGaussian
    'regularizer': 0.000001,
    'metrics_list': ['vorticity', 'ftle', 'lavd', 'dra', 'ftq']
}

# Kernel Parameters
kernel_parameters = {
    'sigma': 0.03,
    'l': None
}

# combine
lgr_parameters = {
    'regression_parameters': regression_parameters,
    'kernel_parameters': kernel_parameters
}

# strings for folder output.
if regression_parameters['flow_time_domain'] is not None:
    time_str = [round(n,1) for n in regression_parameters['flow_time_domain']]
else:
    time_str = '[None]'

if regression_parameters['analysis_increment'] is not None:
    inc_str = round(regression_parameters['analysis_increment'],3)
else:
    inc_str = 'None'
    
if regression_parameters['regression_type'] is not None:
    reg_str = regression_parameters['regression_type']
else:
    reg_str = 'None'
    
if regression_parameters['regularizer'] is not None:
    lam_str = f"10^{round(math.log10(regression_parameters['regularizer']))}"
else:
    lam_str = 'None'

# detection folder name
output_fldr_name = f"t{time_str}_inc{inc_str}_{reg_str}_lam{lam_str}"

# Add a folder to the file structure.
file_structure['output_directory'] = output_fldr_name


##################################################
# Visualization parameters

output_parameters = {
    'sam_model_path': r'C:\Users\Tanner\Documents\Code\Matlab\Shear_Layer_Collaboration_Round2\Code\ParticleDetectionNetwork\ParticleDetectionNetwork\CV4FlowStructures\Models\SAM\sam_vit_h_4b8939.pth',
    'sam_model_type': 'vit_h',
    'frame_offset': 0,
    'mask_size_threshold': 10000,
    'JPEG_quality': 90,
    'output_framerate': None,
    'parallel_processors': 50,
    'colormaps': ['bwr', 'gray2hot', 'gray2cool', 'highContrast_b2r_white', 'coolwarm'],
    'clims': [[-7, 7], [0, 1.25], [0, 1], [-1, 1], [-1, 1]],
    'interpolation_parameters': {
        'kernel': 'linear',
        'smoothing': 0.02,
        'neighbors': None,
        'epsilon': None
    },
    # 'interpolation_parameters': None,
    'flow_mask': None
}


##################################################
# Create the parameters file

parameters = {
    'file_structure': file_structure,
    'recording_parameters': recording_parameters,
    'detection_parameters': detection_parameters,
    'tracking_parameters': tracking_parameters,
    'lgr_parameters': lgr_parameters,
    'output_parameters': output_parameters,
}

parameters_name = f"{base_name}_parameters_{parameters_id}.json"
parameters_path = os.path.join(base_directory, parameters_name)

with open(parameters_path, "w") as outfile:
    json.dump(parameters, outfile)
