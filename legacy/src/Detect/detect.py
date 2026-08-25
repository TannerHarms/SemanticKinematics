

# Imports:
import os
import sys
import numpy as np
import torch
import torch.utils.data
import cv2

from torchvision import transforms as T

# sys.path.insert(0, 'C:\Users\Tanner\Documents\Code\Matlab\Shear_Layer_Collaboration_Round2\Code\ParticleDetectionNetwork\ParticleDetectionNetwork\CV4FlowStructures\src')
from FileMan import fileman as fm


def ImportDetectionModel(det_parameters):
    '''
    Prepare the detection model for use.  
    '''
    # Parameters
    model_path = det_parameters["detection_model_parameters"]["model_path"]
    weights_path = det_parameters["detection_model_parameters"]["model_weights_path"]
    model_id = det_parameters["detection_model_parameters"]["model_id"]
    dev = det_parameters["detection_model_parameters"]["device"]
    
    # Loading the model
    print(f'loading detection model: {model_id}')
    model = torch.load(model_path)
    model.load_state_dict(torch.load(weights_path))
    
    # Choosing the device and setting to eval mode
    if dev == 'cuda':
        device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    else:
        device = torch.device('cpu')
    model.to(device)
    model.eval()
    
    return model, device


def ImportVideo(parameters):
    '''
    Prepare the data for detection.  
    '''
    base_fldr = parameters["file_structure"]["base_directory"]
    vid_name = parameters["file_structure"]["data_name"]
    vid_path = os.path.join(base_fldr, vid_name)
    print(f'Loading the video: {vid_name}')
    
    return read_video_frames(vid_path)


def read_video_frames(video_path):
    '''
    Capture frames from the video.
    '''
    # Open the video file
    cap = cv2.VideoCapture(video_path)

    # Get the total number of frames in the video
    num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Initialize an empty numpy array to store the frames
    frames = np.empty((num_frames, ), dtype=np.ndarray)

    # Loop through each frame in the video and store it in the numpy array
    for i in range(num_frames):
        ret, frame = cap.read()
        if not ret:
            break
        # PILframe = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        frames[i] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Release the video capture object
    cap.release()

    # Return the numpy array containing the frames
    return frames


def DetectParticles(parameters, save_interval):
    
    # specify detection parameters
    det_params = parameters["detection_parameters"]
    tiling_params = det_params["tiling_parameters"]
    thresholds = det_params["detection_thresholds"]
    dx = tiling_params["pix_x"]
    dy = tiling_params["pix_y"]
    overlap = tiling_params["overlap"]
    objectness_thresh = thresholds["objectness_threshold"]
    mask_pixel_thresh = thresholds["mask_pixel_threshold"]
    
    # Loading in the detection model
    model, device = ImportDetectionModel(parameters["detection_parameters"])
    
    # Loading in the video
    frames = ImportVideo(parameters)
    
    # save file
    det_dir = fm.get_test_directory(parameters, "detection_directory")
    data_name = os.path.splitext(parameters["file_structure"]["data_name"])[0]
    detect_save_path = os.path.join(det_dir, f"{data_name}_detections.nc")
    
    # loop through all frames making detections along the way.  
    masked_frames = []
    mask_info = []
    video_frames = []
    for i, frame in enumerate(frames):
        # break the image into tiles
        tiles = tile_image(frame, dx, dy, overlap)

        # process tiles
        masked_frame, info = identify_masks_in_tiles(model, device, tiles, frame, 
                                                     obj_thresh=objectness_thresh,
                                                     pix_thresh=mask_pixel_thresh)
        masked_frames.append(masked_frame)
        mask_info.append(info)
        video_frames.append(frame)
        
        # periodically save.
        if i % save_interval == 0:
            print(f"Saving.  {i} frames out of {len(frames)} processed.")
            data = (video_frames, masked_frames)
    
    # save the final results.
    print(f"Saving.  {i} frames out of {len(frames)} processed.")
    data = (video_frames, masked_frames, mask_info)
    fm.save_detections(data, detect_save_path)


def tile_image(image: np.ndarray, dx: int, dy: int, overlap: float) -> list:
    '''
    Segment the image into overlapping tiles so that the object detector may be more 
    effective with small objects. 
    '''
    # size of the original image
    ny, nx, _ = np.shape(image)
    
    # number of pixels overlapping
    overlap_pix_x = int(dx * overlap)
    overlap_pix_y = int(dy * overlap)
    
    # initialize the algorithm
    x0 = 0;  x1 = x0 + overlap_pix_x
    y0 = 0;  y1 = y0 + overlap_pix_y
    
    # iterate until the image has been chunked up
    tiles = []
    yflag = False
    while not yflag:
        xflag = False
        x0 = 0
        while not xflag:
            x1 = x0 + dx
            y1 = y0 + dy
            if x1 >= nx:
                x_subtract = x1-nx
                x0 -= x_subtract
                x1 -= x_subtract
                xflag = True
            if y1 >= ny:
                y_subtract = y1-ny
                y0 -= y_subtract
                y1 -= y_subtract
                yflag = True
            tile = image[y0:y1, x0:x1]
            tiles.append(((y0, x0), tile))
            
            # update x
            x0 += dx - overlap_pix_x
        # update y
        y0 += dy - overlap_pix_y
            
    return tiles


# Convert an image to a tensor in pytroch
image_to_tensor = T.ToTensor()


def apply_model_to_image(model, device, frame, thresh=0.8):
    # frame as a tensor
    img = image_to_tensor(frame)
    
    # Get the prediction
    with torch.no_grad():
        prediction = model([img.to(device)])
    
    # Prediction masks: 
    masks = prediction[0]['masks'][:, 0].mul(255).byte().cpu().numpy()
    scores = prediction[0]["scores"][:].cpu().numpy()
    
    good_masks = []
    for i, s in enumerate(scores):
        if s >= thresh:
            good_masks.append(masks[i,:,:])
    good_masks = np.array(good_masks)
    
    return good_masks


# Process overlapping masks
def process_masks(mask1, mask2):

    if not len(mask1) == 0:
        A_set = set([(a,b) for a, b in zip(mask1[0], mask1[1])])
        B_set = set([(a,b) for a, b in zip(mask2[0], mask2[1])])
        
        return (list(A_set | B_set), [])
    else:
        B_set = set([(a,b) for a, b in zip(mask2[0], mask2[1])])
        return ([], list(B_set))


# Identify masks in all individual tiles.
def identify_masks_in_tiles(model, device, tiles, image, obj_thresh=0.8, pix_thresh=175):
    
    ny, nx, _ = np.shape(image)
    
    mask_frame = np.zeros((ny,nx), dtype=np.int16)
    mask_info = {}

    c = 0   # tile counter
    d = 0   # mask counter
    for tile in tiles:
        if c % 25 == 0:
            print(f"{c} out of {len(tiles)}")
        c += 1
        img = tile[1]
        masks = apply_model_to_image(model, device, img, obj_thresh)

        # Deal with overlapping masks
        for mask in masks:
            # Initialize the mask
            mask_indices = np.where(mask >= pix_thresh) + np.array(tile[0]).reshape(-1,1)
            
            # Identify all masks that overlap with the new mask:
            overlapping = np.unique(mask_frame[tuple(mask_indices)]).tolist()
            overlapping = [int(x) for x in overlapping if x != 0]
            
            # Address overlapping masks.
            d += 1
            
            # Compute union of overlapping masks
            overlapping_bool = np.in1d(mask_frame, overlapping).reshape(mask_frame.shape)
            mask_overlap_idxs = np.where(overlapping_bool)
            if not len(overlapping) == 0:
                mask_indices, _ = process_masks(mask_indices, mask_overlap_idxs)
                mask_indices = np.array(mask_indices).T.tolist()
            
            # mask info
            try:
                pos = np.mean(mask_indices, axis=1)              # centroid
                mins = np.min(mask_indices, axis=1)
                maxs = np.max(mask_indices, axis=1)
                bbox = [mins[1], mins[0], maxs[1], maxs[0]]     # bounding box
                info = {
                    "idx" : d,
                    "bbox" : bbox,
                    "pos" : pos
                }
                mask_info[d] = info
            except:
                continue    # TODO fix this
            
            # Add the mask to the mask_frame using a unique integer. 
            mask_frame[tuple(mask_indices)] = d
    
    print(f"{d} particles detected.")
    return mask_frame, mask_info
