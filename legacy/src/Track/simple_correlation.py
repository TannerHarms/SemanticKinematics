

# General imports
import os, sys, glob, copy, pickle, yaml

# Math and CV imports
import numpy as np
import cv2
from scipy.stats import wasserstein_distance
from scipy.signal import correlate2d
from scipy.ndimage import shift
from scipy.linalg import null_space
from scipy.spatial import KDTree
from sklearn.neighbors import NearestNeighbors
from scipy.ndimage.measurements import label

# Plotting
from matplotlib import pyplot as plt

# Local modules
from FileMan import fileman as fm
from Calibrate import calibrate as cal
from Trajectory import trajectory as tr
from Trajectory import merge_trajectories as mt


# -------------------------------------------------------------------------- #
# Calling function
# -------------------------------------------------------------------------- #

def track_particles(parameters, data, f0=None, df=None, save_freq=50):
    
    # parsing the data
    frames = data[0]
    masks = data[1]
    particle_data = data[2]
    
    # getting necessary parameters
    dt = 1/parameters["recording_parameters"]["video_metadata"]["frame_rate"]
    method_params = parameters["tracking_parameters"]["method_parameters"]
    merge_params = parameters["tracking_parameters"]["merge_parameters"]
    min_track_len = parameters["tracking_parameters"]["min_track_length"]
    trk_dir = fm.get_test_directory(parameters, "tracking_directory")
    data_name = os.path.splitext(parameters["file_structure"]["data_name"])[0]
    trajectory_save_path = os.path.join(trk_dir, f"{data_name}_trajectories.nc")
    
    # Range of frames to be processed
    if f0 is None:
        f0 = 0
    if df is None:
        df = len(particle_data)-1
    
    # Initialize Trajectories starting with the circles identified in the first image
    sensor_trajectories = initializeTrajectories(particle_data[f0])
    
    # Iterate through all image pairs, updating the trajectories as we go. 
    print("processing trajectories")
    sensor_trajectories = []
    for i in range(f0,f0+df):
        
        if i%1 == 0:
            print(f'tracking {i}')
        
        if not particle_data[i] is None and not particle_data[i+1] is None:
            im1_tuple = (frames[i], particle_data[i])
            im2_tuple = (frames[i+1], particle_data[i+1])
            frame_number = i
            
            processPair(sensor_trajectories, im1_tuple, im2_tuple, frame_number, dt, method_params)
            sensor_trajectories = cull_trajectories(sensor_trajectories, min_track_len, frame=i+1)
            
        if i%save_freq == 0 and i != 0:
               
            world_trajectories = apply_calibration(sensor_trajectories, parameters)
            data = (sensor_trajectories, world_trajectories)
            fm.save_trajectories(data, trajectory_save_path)
            
            # print trajectory set statistics:
            n_traj = len(world_trajectories)
            lens = [len(t.pos) for t in world_trajectories]
            mean_len = np.mean(lens)
            std_len = np.std(lens)
            max_len = np.max(lens)
            med_len = np.median(lens)
            print(f"There are {n_traj} trajectories in this data set.  The mean length is {mean_len} with " + 
                f"standard deviation {std_len} and max length of {max_len}.  The median length is {med_len}.")
            
            len10  = len([l for l in lens if l >= 10])
            len50  = len([l for l in lens if l >= 50])
            len100 = len([l for l in lens if l >= 100])
            print(f"There are {len10} trajectories >= 10 long, {len50} trajectories >= 50 long, " + 
                f"and {len100} trajectories >= 100 long.")

    sensor_trajectories = cull_trajectories(sensor_trajectories, min_track_len)
    if merge_params['merge']:
        sensor_trajectories = merge(sensor_trajectories, dt, merge_params)
    world_trajectories = apply_calibration(sensor_trajectories, parameters)
    data = (sensor_trajectories, world_trajectories)
    
    return data


def merge(sensor_trajectories, dt, merge_params):
    print("Merging trajectories...")
    sensor_trajectories = mt.merge_trajectories(sensor_trajectories, 
                                                merge_params['n_steps'], 
                                                merge_params['polynomial_order'], 
                                                merge_params['acc_threshold'], 
                                                dt)
    # sensor_trajectories = []
    # for t in merged_trajectories:
    #     traj_obj = tr.trajectory(
    #         t.pos,
    #         t.t
    #     )
    #     sensor_trajectories.append(traj_obj)     
        
    return sensor_trajectories


def cull_trajectories(trajectory_list, min_traj_len, frame=False):
        
    # Remove short trajectories
    culled_data = []
    for part in trajectory_list:
        
        # Keep the particle if it is longer than the min length
        if len(part.pos) >= min_traj_len:
            culled_data.append(part) 
            
        # Also keep the particle if the last recorded position is the last frame
        elif len(part.pos) < min_traj_len and part.t[-1] == frame:
            culled_data.append(part)
        
    return culled_data


# -------------------------------------------------------------------------- #
# Apply Calibration to Trajectories
# -------------------------------------------------------------------------- #

def get_particle_list(particle_data, frame):
    frame_dict = particle_data[frame]
    return [v for k, v in frame_dict.items()]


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

# -------------------------------------------------------------------------- #
# Correlation-based tracking
# -------------------------------------------------------------------------- #
'''
Find the location of the cross-correlation peak between two images.
'''
def getCrossCorrelationPeak(template, test_image, center, bbox, pix_add=75, iterations=1):
    
    ny, nx = np.shape(test_image)
    ny1, nx1 = np.shape(template)
    c1 = (nx1/2, ny1/2)
    
    def matchTemplate(template, test_image, mult):

        y0 = int(np.max((0,bbox[1] - pix_add)))
        x0 = int(np.max((0,bbox[0] - pix_add)))
        y1 = int(np.min((bbox[3] + pix_add)))
        x1 = int(np.min((bbox[2] + pix_add)))

        Image2 = test_image[y0:y1, x0:x1]
        
        ny2, nx2 = np.shape(Image2)
        c2 = (nx2/2, ny2/2)
        
        # Perform cross-correlation
        result = cv2.matchTemplate(Image2, template, cv2.TM_CCORR_NORMED)

        # Find the location of the peak
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)  # returns in (x, y) format.
        peak_location = [x+y for x, y in zip(max_loc, c1)]
        
        translation = [peak_location[1]-c2[1], peak_location[0]-c2[0]]

        return translation, np.max(result)
    
    new_center = center.copy()
    total_translation = [0, 0]
    for i in range(iterations):
        
        # Compute translation
        translation, score = matchTemplate(template, test_image, pix_add)
        
        # accumulate translation
        total_translation = [t0 + t1 for t0,t1 in zip(total_translation,translation)]
        
        # Create a new circle
        new_center = (new_center[0]+translation[0], new_center[1]+translation[1])
        
    peak_location = [new_center[0]+total_translation[0], new_center[1]+total_translation[1]]

    return peak_location, total_translation, score


'''
Initialize a list of trajectories from the first set of circles.
'''
def initializeTrajectories(mask_list):
    
    trajectories = []
    
    for mask in mask_list:
        pos = mask["pos"]
        p = tr.trajectory(pos, 0)
        trajectories.append(p)
        
    return trajectories


'''
Process an image pair:
'''
def processPair(trajectories, old_image_tuple, new_image_tuple, frame_number, dt, 
                method_params):
    
    '''
    Compare new centers with identified circles in the next frame.  
    '''
    
    # import parameters
    search_added_pix = method_params["search_added_pix"]
    xcorr_iterations = method_params["xcorr_iterations"]
    velocity_threshold = method_params["velocity_threshold"]
    acceleration_threshold = method_params["acceleration_threshold"]
    xcorr_coef_threshold = method_params["xcorr_coef_threshold"]
    nearness_threshold = method_params["nearness_threshold"]
    
    def validateCircles(peak_list, masks):
        
        def getVel(pos0, pos1, dt):
            vel = (pos1 - pos0)/dt
            return np.linalg.norm(vel)
        
        # KDTree for nearest neighbors in the identified circles in the new image.
        points = [mask["pos"] for mask in masks]
        tree = KDTree(points)
        
        # Initialize list for valid particles
        valid_particles = []
        
        # Validate the propagated centers
        for i, (new_loc, old_loc, score) in enumerate(peak_list):
            _, nearest_neighbor_index = tree.query(new_loc)
            nearest_neighbor = points[nearest_neighbor_index]
            
            # Put the data in x,y format.
            nearest_neighbor = nearest_neighbor[::-1]
            new_loc = new_loc[::-1]
            old_loc = old_loc[::-1]
            
            # print(getVel(old_loc, new_loc, dt))
            if getVel(old_loc, new_loc, dt) < velocity_threshold:    # check velocity
                if np.linalg.norm(np.array(new_loc) - np.array(nearest_neighbor)) < nearness_threshold:  #pixel distance
                    valid_particles.append( (nearest_neighbor, old_loc) ) # Append the identified circle center
                else:
                    if score > xcorr_coef_threshold:
                        valid_particles.append( (new_loc, old_loc) )    # append the correlated position
        
        return valid_particles
                    

    def checkMasks(image1, image2, masks):
        
        # image size
        ny, nx = np.shape(image1)
        
        # List of correlation peak locations and scores
        peak_list = []
        
        # Iterate through all circles.
        for mask in masks:
            
            # mask variables
            bbox = mask["bbox"]
            pos = mask["pos"]
            
            # slightly expand the template window
            ry = bbox[3]-bbox[1];  rym = ry*1.1
            rx = bbox[2]-bbox[0];  rxm = rx*1.1
            y0 = int(np.max((0,bbox[1] - 0.5*(rym - ry))))
            x0 = int(np.max((0,bbox[0] - 0.5*(rxm - rx))))
            y1 = int(np.min((ny,bbox[3] + 0.5*(rym - ry))))
            x1 = int(np.min((nx,bbox[2] + 0.5*(rxm - rx))))
            
            # Get the template for comparing the next frame
            template = image1[y0:y1, x0:x1]
            
            # Compute the correlation peak location in the second image
            try:
                peak_location, translation, score = getCrossCorrelationPeak(template, image2, pos, bbox, 
                                                                            pix_add=search_added_pix, 
                                                                            iterations=xcorr_iterations)
                
                # The old location of the particle
                old_location = (pos)
                
                # Append to list
                peak_list.append( (np.array(peak_location), np.array(old_location), score) )
            except:
                continue
                
        return peak_list            
    
    def getAcc(oldpos, newpos, dt):
        acc = (np.array(newpos) - 2*np.array(oldpos[1]) + np.array(oldpos[0]))/(dt**2)
        return np.linalg.norm(acc)
    
    # shorthand
    im1, masks1 = old_image_tuple
    im2, masks2 = new_image_tuple
    t = frame_number
    
    # Continue if empty masks
    if len(masks1) == 0:
        return trajectories
    if len(masks2) == 0:
        return trajectories
    
    # Convert to grayscale
    im1 = cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY)
    im2 = cv2.cvtColor(im2, cv2.COLOR_BGR2GRAY)
    
    # Check in the forward direction
    peak_list_forwards = checkMasks(im1, im2, masks1)
        
    # Validate the circles
    valid_forwards = validateCircles(peak_list_forwards, masks2)
            
    # Update existing particle trajectories.
    new_trajectories = []
    for new_loc, old_loc in valid_forwards:
        
        for traj in trajectories:
            
            # if the last position of a trajectory is close to the in-frame detected position
            if traj.t[-1] == frame_number and np.linalg.norm(np.array(traj.pos[-1]) - np.array(old_loc)) < nearness_threshold:
                
                # Apply the acceleration threshold
                if len(traj.pos) > 1 and getAcc(traj.pos[-2:], new_loc, dt) < acceleration_threshold:
                    traj.update(new_loc, t+1)
                    break
                    
        else: 
            new_trajectories.append((new_loc, old_loc))
    
    # Add in new particles
    for new_loc, old_loc in new_trajectories:
        p = tr.trajectory(old_loc,t)
        p.update(new_loc, t+1)
        trajectories.append(p)
        
    return trajectories
