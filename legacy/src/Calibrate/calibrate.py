import os
import yaml
import cv2
import numpy as np


# Load in the calibration information.
def readCalibration(parameters):
    
    # read the file if not stored in camera calibration
    cal_params = parameters["recording_parameters"]["camera_calibration_parameters"]

    # read the data
    camera_matrix = cal_params['camera_matrix']
    if camera_matrix is not None:
        camera_matrix = np.array(camera_matrix, dtype=np.float64)
        
    distortion_coefficients = cal_params['distortion_coefficients']
    if distortion_coefficients is not None:
        distortion_coefficients = np.array(distortion_coefficients, dtype=np.float64)
        
    homography_matrix = cal_params['homography_matrix']
    if homography_matrix is not None:
        homography_matrix = np.array(homography_matrix, dtype=np.float64)
    
    rotation = cal_params['rotation']
    if rotation is not None:
        rotation = np.array(rotation, dtype=np.float64)
    else:
        rotation = np.eye(2)
    
    center_translation = cal_params["center_translation"]
    if center_translation is None:
        center_translation = np.array([0,0])
    else:
        center_translation = np.array(center_translation)
    
    return (camera_matrix, distortion_coefficients, homography_matrix, rotation, center_translation)

# Load in the calibration information.
def readCalibrationFile(filename):
    # open the calibration file
    with open(filename, 'r') as f:
        # load the YAML data
        calib_data = yaml.load(f, Loader=yaml.FullLoader)
    
    camera_matrix = calib_data['camera_matrix']['data']
    distortion_coefficients = calib_data['distortion_coefficients']['data']
    homography_matrix = calib_data['homography_matrix']['data']
    
    camera_matrix = np.array(camera_matrix, dtype=np.float64).reshape((3, 3))
    distortion_coefficients = np.array(distortion_coefficients, dtype=np.float64).reshape((1, 5)).squeeze()
    homography_matrix = np.array(homography_matrix, dtype=np.float64).reshape((3, 3))

    return (camera_matrix, distortion_coefficients, homography_matrix)

# Apply Camera Callibration
def applyCalibration(sensorPoints, camera_matrix, distortion_coeffs):
    
    if camera_matrix is not None:
        # Undistort sensor points
        undistortedPoints = cv2.undistortPoints(sensorPoints, 
                                                camera_matrix, 
                                                distortion_coeffs, 
                                                P=camera_matrix # Prevent normalization
                                                )

        # Convert back to Cartesian coordinates
        calibratedPoints = undistortedPoints[:, :2].squeeze()
        
    else:
        calibratedPoints = sensorPoints

    return calibratedPoints

# Apply homography
def applyHomography(calibratedPoints, homography, rotation, center_translation):
    if homography is not None:    
        
        # If supplied rotation is 3d, apply it to the homography
        if rotation.shape[0] == 3:
            homography = rotation @ homography
            
        # Apply homography transformation
        transformedPointsHom = cv2.perspectiveTransform(calibratedPoints.reshape(-1,1,2), homography)
        
        if rotation.shape[0] == 2:
            # Convert back to Cartesian coordinates
            transformedPoints = transformedPointsHom[:, 0, :2].squeeze()
            transformedPoints = (transformedPoints - 
                                [center_translation[0], center_translation[1]]) @ rotation # includes rotation
        else:
            transformedPoints = transformedPointsHom[:, 0, :2].squeeze() + center_translation
    
    else:
        transformedPoints = calibratedPoints
    
    return transformedPoints