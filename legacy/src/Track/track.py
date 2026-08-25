import os, copy
import numpy as np

from FileMan import fileman as fm
from Calibrate import calibrate as cal
from Trajectory import merge_trajectories as mt
from Trajectory import trajectory as tr

def TrackParticles(parameters, save_freq=50):
    '''
    Dispatcher for implemented tracking algorithms.  
    '''
    
    # load in the stored detection data.
    det_dir = fm.get_test_directory(parameters, "detection_directory")
    data_name = os.path.splitext(parameters["file_structure"]["data_name"])[0]
    detect_data_path = os.path.join(det_dir, f"{data_name}_detections.nc")
    data = fm.load_detections(detect_data_path)
    
    # tracking directory details
    trk_dir = fm.get_test_directory(parameters, "tracking_directory")
    data_name = os.path.splitext(parameters["file_structure"]["data_name"])[0]
    trajectory_save_path = os.path.join(trk_dir, f"{data_name}_trajectories.nc")
    
    trk_params = parameters["tracking_parameters"]
    if trk_params["tracking_method"] == "simple_correlation":
        from Track.simple_correlation import track_particles
        data = track_particles(parameters, data, save_freq=save_freq)
        
    # elif () # add other tracking methods here.
    
    else:
        raise ValueError("Invalid tracking method specified.  Terminating.")

    # Smooth trajectories if specified
    smoothing_params = trk_params["smoothing_parameters"]
    if smoothing_params:
        for t in data[1]:
            t.smooth(smoothing_params)
        
    # save the trajectories:
    fm.save_trajectories(data, trajectory_save_path)
    
    
def RecalibrateTracks(parameters, old_parameters):
    # load in the stored trajectories
    old_trk_dir = fm.get_test_directory(old_parameters, "tracking_directory")
    data_name = os.path.splitext(old_parameters["file_structure"]["data_name"])[0]
    trajectory_data_path = os.path.join(old_trk_dir, f"{data_name}_trajectories.nc")
    
    print('loading')
    trajectory_tuple = fm.load_trajectories(trajectory_data_path)  
    sensor_tracks = trajectory_tuple[0]
    print('loaded')
    
    # calibrate
    world_tracks = apply_calibration(sensor_tracks, parameters)
    
    # combine
    data = (sensor_tracks, world_tracks)
    
    # New trajectory path
    trk_dir = fm.get_test_directory(parameters, "tracking_directory")
    data_name = os.path.splitext(parameters["file_structure"]["data_name"])[0]
    trajectory_save_path = os.path.join(trk_dir, f"{data_name}_trajectories.nc")
    
    # save the trajectories:
    fm.save_trajectories(data, trajectory_save_path)
    
    
def apply_calibration(sensor_trajectories, parameters):

    # load the calibration parameters
    calibration = cal.readCalibration(parameters)
    camera_matrix = calibration[0]
    distortion_coefficients = calibration[1]
    homography_matrix = calibration[2]
    rotation = calibration[3]
    center_translation = calibration[4]
    fs = parameters["recording_parameters"]["video_metadata"]["frame_rate"]
    
    # Apply the calibration
    calibrated_trajectories = copy.deepcopy(sensor_trajectories)
    for i, t in enumerate(sensor_trajectories):
        pos_undistorted = cal.applyCalibration(np.array(t.pos), camera_matrix, distortion_coefficients)
        pos_transformed = cal.applyHomography(pos_undistorted, homography_matrix, rotation, center_translation)
        calibrated_trajectories[i].pos = [p for p in pos_transformed]               # real position
        calibrated_trajectories[i].t = [T/fs for T in calibrated_trajectories[i].t] # real time
    
    return calibrated_trajectories