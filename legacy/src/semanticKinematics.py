
import os
import sys
import json
import logging

dir_path = os.path.dirname(os.path.realpath(__file__))
os.chdir(dir_path)
sys.path.append(dir_path)

import Detect.detect as det
import Track.track as trk
import LGR.lgr as lgr
import Viz.viz as viz
from FileMan.fileman import *

logging.basicConfig(
    filename='lgr_compute.log',  # Log file name
    filemode='w',        # Append mode
    format='%(asctime)s - %(levelname)s - %(message)s',
    level=logging.DEBUG  # Log level
)
logger = logging.getLogger()


# ------------------------------------------------------------------- #
# Read in a parameters file (input)

nameslist = [
    # r'ST_ImpStop_100mmps_Tracers_AS_Run01_100Hz_compressed_parameters_test.json',
    # r'ST_ImpStop_100mmps_Tracers_LS_Run00_01_100Hz_compressed_parameters_test.json',
    # r'ST_ImpStop_100mmps_Tracers_SS_Run02_100Hz_compressed_parameters_test.json'
    # r'ST_ImpStop_100mmps_Tracers_R_Run01_100Hz_compressed_parameters_test.json',
    # r'ST_ImpStop_100mmps_Tracers_BW_Run03_100Hz_compressed_parameters_test.json',
    # r'ST_ImpStop_100mmps_Tracers_SR_Run00_100Hz_compressed_parameters_test.json',
    # r'ST_ImpStop_100mmps_Tracers_AD_Run02_100Hz_compressed_parameters_test.json'
    r'2024-04-10_TurtlePonds_35mmLens_parameters_FT2sec.json'
]
folderslist = [
    # r'E:\Data\SurfaceTracers\100Hz'
    # r'I:\SurfaceTracerData\TannerHarms_SurfaceTracerCharacterization\Analyses\ImpulsivelyStoppedAirfoil\100mmps\Debris_SR\LGR'
    r'E:\Data\TurtlePonds\24-04-10\35mmLens\video'
]


# Loop through different cases:
for i, name in enumerate(nameslist):
    # Collect parameters file path
    if len(folderslist) == 1:
        folder = folderslist[0]
    elif len(folderslist) == len(nameslist):
        folder = folderslist[i]
    else:
        raise ValueError("folderslist must contain only one entry or as many entries as nameslist.")
    
    parameters_file = folder + f'\{name}'
    
    print(f"\nOpening file {name}.\n")
    try:
        with open(parameters_file, 'r') as f:
            parameters = json.load(f)
    except Exception as e:
        logger.error(f"An unexpected error occurred while loading parameters for {parameters_file}.")
        logger.error(f"{e}")
        logger.error(f"Continuing to next file path")
        print(f"Encountered and error in {parameters_file}.  See log.")
        continue

    # ------------------------------------------------------------------- #
    # Detect Particles in each frame

    print(f"\nDetections: {name}.\n")
    # try:
    # Check if detection has already been done for these parameters
    compute_detections = compare_parameters(parameters, 'detection_directory', 'detection_parameters')
    print(f"Compute Detections: {compute_detections}")

    if compute_detections:
        # Print statement for computing detections
        print("\nPerforming Detections \n")
        
        # Process the frames
        save_interval = 50
        det.DetectParticles(parameters, save_interval)
    # except Exception as e:
    #     logger.error(f"An unexpected error occurred while performing detections in {parameters_file}.")
    #     logger.error(f"{e}")
    #     logger.error(f"Continuing to next file path")
    #     print(f"Encountered and error in {parameters_file}.  See log.")
    #     continue

    # ------------------------------------------------------------------- #
    # Track Particle Trajectories

    print(f"\nTracking: {name}.\n")
    # try:
        # Check if tracking has already been done for these parameters
    compute_tracks = compare_parameters(parameters, 'tracking_directory', 'tracking_parameters')
    
    # Store old parameters
    if not compute_tracks:
        trk_dir = get_test_directory(parameters, "tracking_directory")
        old_parameters_file = folder + f'\{name}'
        with open(old_parameters_file, 'r') as f:
            old_parameters = json.load(f)
    
    compute_tracks_2 = compare_parameters(parameters, 'tracking_directory', 'recording_parameters')
    print(f"Compute Tracks: {compute_tracks}")

    if compute_tracks or compute_tracks_2:
        if compute_tracks:
            # Print statement for computing tracks
            print("\nPerforming Tracking \n")
            
            # track particles
            save_interval = 50
            trk.TrackParticles(parameters, save_freq=save_interval)
        else: 
            # Print statement for recalibrating tracks
            print("\nRecalibrating Tracks \n")
            trk.RecalibrateTracks(parameters, old_parameters)
            
    # except Exception as e:
    #     logger.error(f"An unexpected error occurred while tracking trajectories in {parameters_file}.")
    #     logger.error(f"{e}")
    #     logger.error(f"Continuing to next file path")
    #     print(f"Encountered and error in {parameters_file}.  See log.")
    #     continue
        

    # ------------------------------------------------------------------- #
    # Identify Flow Structures

    print(f"\nLGR: {name}.\n")
    try:
        # Check if LGR has already been done for these parameters
        compute_regression = compare_parameters(parameters, 'lgr_directory', 'lgr_parameters')
        print(f"Compute Regression: {compute_regression}")

        if compute_regression:
            # Print statement for processing trajectories
            print("\nPerforming Regression \n")
            
            # Compute LGR on the identified trajectories.
            lgr.ProcessTrajectories(parameters)
    except Exception as e:
        logger.error(f"An unexpected error occurred while performing LGR in {parameters_file}.")
        logger.error(f"{e}")
        logger.error(f"Continuing to next file path")
        print(f"Encountered and error in {parameters_file}.  See log.")
        continue
        

    # ------------------------------------------------------------------- #
    # Output Visualizations

    print(f"\nVisualization: {name}.\n")
    # try:
    # Check if visualizations have already been done for these parameters
    compute_visualizations = compare_parameters(parameters, 'output_directory', 'output_parameters')
    print(f"Compute Visualizations: {compute_visualizations}")

    if compute_visualizations:
        # Print statement for producing output.
        print("\nOutputting Visualizations \n")
        
        # Plot masks of tracked particles onto the image colored by metrics
        viz.GenerateVisualizations(parameters)
    # except Exception as e:
    #     logger.error(f"An unexpected error occurred while visualizing data in {parameters_file}.")
    #     logger.error(f"{e}")
    #     logger.error(f"Continuing to next file path")
    #     print(f"Encountered and error in {parameters_file}.  See log.")
    #     continue