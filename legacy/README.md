# Semantic Kinematics

This repository contains code for semantic kinematics analysis. The project includes various modules for detection, tracking, visualization, and file management.

## Table of Contents

- [Installation](#installation)
- [Usage](#usage)
- [Contributing](#contributing)
- [License](#license)

## Setup

### Prerequisites

- Python 3.x

### Installation

1. Clone the repository:

   ```sh
   git clone https://github.com/yourusername/SemanticKinematics.git
   cd SemanticKinematics
   ```
2. Create a virtual environment:

   ```sh
   python -m venv venv
   ```
3. Activate the virtual environment:

   - On Windows:

     ```sh
     venv\Scripts\activate
     ```
   - On macOS/Linux:

     ```sh
     source venv/bin/activate
     ```
4. Install the required packages:

   ```sh
   pip install -r requirements.txt
   ```

## Requirements

The required Python packages are listed in the requirements.txt file:

dill==0.3.7
matplotlib==3.7.2
netCDF4==1.6.5
netCDF4==1.7.1.post2
numpy==1.24.3
opencv_contrib_python==4.8.0.76
opencv_python==4.8.0.76
pandas==2.2.3
PyYAML==6.0.1
PyYAML==6.0.2
scikit_learn==1.3.1
scipy==1.14.1
segment_anything==1.0
skimage==0.0
torch==2.0.1+cu118
torchvision==0.15.2+cu118
xarray==2023.12.0

## Usage

1. Supply a video file for analysis
2. Fill in generateParameters.py with the video path specified and with all desired parameters appropriately input.  Running this will generate a JSON file that contains all of the parameters for the given implementation.
3. Run semanticKinematics.py to process the data.  A directory structure will be generate containing the results of the analysis.
4. (Optional) Evaluate the processed results using testResults.py.

## Contributing

Contributions are welcome! Please open an issue or submit a pull request for any changes.

## License

This project is licensed under the MIT License - see the LICENSE file for details.
