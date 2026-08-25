import os
import glob
import numpy as np
import torch
import matplotlib.pyplot as plt
import cv2
from skimage.segmentation import find_boundaries

from segment_anything import sam_model_registry, SamAutomaticMaskGenerator, SamPredictor


# --------------------------------------------------------------------------------------#
# Image Acquisition
def read_images_from_folder(foldername, format='*.jpg', images_to_import='all'):
    # Get the list of files in the folder matching the specified format
    file_list = sorted(glob.glob(os.path.join(foldername, format)))

    # Determine the number of images to load
    if images_to_import == 'all':
        image_indices = [i for i in range(len(file_list))]
    else:
        image_indices = images_to_import

    images = []  # List to store the loaded images

    # Iterate over the files and load the images
    for i in image_indices:
        file_path = file_list[i]
        image = cv2.imread(file_path)

        if image is not None:
            images.append(image)
        else:
            print(f"Failed to load image: {file_path}")

    return images


def read_images_from_video(filename):
    # Create a VideoCapture object to read the video file
    cap = cv2.VideoCapture(filename)

    # Check if the video file was successfully opened
    if not cap.isOpened():
        print("Error opening video file")
        return None

    # Create an empty list to store the images
    images = []

    # Read frames from the video file until there are no more frames
    while True:
        # Read the next frame from the video file
        ret, frame = cap.read()

        # If the frame was not successfully read, break out of the loop
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Append the frame to the list of images
        images.append(frame_rgb)

    # Release the VideoCapture object
    cap.release()

    # Return the list of images
    return images


# ---------------------------------------------------------------------------------------#
# Mask Visualization
def display_annotations(anns):
    if len(anns) == 0:
        return
    sorted_anns = sorted(anns, key=(lambda x: x['area']), reverse=True)
    ax = plt.gca()
    ax.set_autoscale_on(False)

    img = np.ones((sorted_anns[0]['segmentation'].shape[0], sorted_anns[0]['segmentation'].shape[1], 4))
    img[:, :, 3] = 0
    for ann in sorted_anns:
        m = ann['segmentation']
        color_mask = np.concatenate([np.random.random(3), [0.35]])
        img[m] = color_mask
    ax.imshow(img)


def show_mask(mask, image, color="preset"):
    if isinstance(color, str):
        if color == "random":
            col = (255 * np.random.random(3)).astype(int)
        elif color == "preset":
            col = np.array([45, 200, 77])
    else:
        col = color

    masked_img = np.where(mask[..., None], col, image)
    masked_img = np.uint8(np.squeeze(masked_img))

    # Convert mask to OpenCV matrix and add a 1-pixel black border
    boundaries = np.squeeze(find_boundaries(np.copy(mask)))

    # Apply the mask to the original image with the black border
    out = cv2.addWeighted(image, 0.4, masked_img, 0.6, 0)
    out[boundaries == True] = 0

    return out


# ---------------------------------------------------------------------------------------#
# SAM

def initialize_sam(model_path, model_type):
    sam_checkpoint = model_path

    # Check if CUDA is available
    # if torch.cuda.is_available():
    #     device = torch.device("cuda")
    # else:
    #     device = torch.device("cpu")
    device = torch.device("cpu")

    sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
    sam.to(device=device)

    return sam


def set_predictor_for_image(sam, image):
    predictor = SamPredictor(sam)
    predictor.set_image(image)
    return predictor


def predict_mask(predictor, query, foreground_indicator=1, multioutput=False):
    masks, scores, logits = predictor.predict(
        point_coords=query,
        point_labels=foreground_indicator,
        multimask_output=multioutput,
    )
    return (masks, scores)


def generate_all_masks(sam, image):
    generator = SamAutomaticMaskGenerator(sam)
    masks = generator.generate(image)
    return masks



# TODO include FastSAM capability
# def initialize_sam(model_path, model_type):
#     sam_checkpoint = model_path
    
#     # Check if CUDA is available
#     device = torch.device(
#         "cuda"
#         if torch.cuda.is_available()
#         else "mps"
#         if torch.backends.mps.is_available()
#         else "cpu"
#     )
    
#     if model_type == "fastsam":
#         model = FastSAM(model_path)
#     else:
#         model = sam_model_registry[model_type](checkpoint=sam_checkpoint)
#         model.to(device=device)
        
#     return model, device

# def set_predictor_for_image(model, image, model_type, device):
#     if model_type == "fastsam":
#         everything_results = model(image, device=device, retina_masks=True, imgsz=2048, conf=0.4, iou=0.9,)
#         predictor = FastSAMPrompt(image, everything_results)
#     else:
#         predictor = SamPredictor(model)
#         predictor.set_image(image)
#     return predictor

# def predict_mask(predictor, query, model_type, foreground_indicator=1, multioutput=False):
#     if model_type == "fastsam":
#         masks = predictor.point_prompt(points=query, pointlabel=foreground_indicator)
#         scores = 1
#     else:
#         masks, scores, logits = predictor.predict(
#             point_coords=query,
#             point_labels=foreground_indicator,
#             multimask_output=multioutput,
#         )
#     return (masks, scores)

# def generate_all_masks(sam, image):
#     generator = SamAutomaticMaskGenerator(sam)
#     masks = generator.generate(image)
#     return masks