
#%%

# General imports
import os
import json
import pandas as pd
import netCDF4 as nc
import xarray as xr
import numpy as np
import re

from Trajectory import trajectory as tr


# ----------------------------------------------------------------------------- #
# Functions for creating and managing the directory
def compare_dicts(dict1, dict2): 
    '''
    Recursively compares two dictionaries.
    '''
    if len(dict1) != len(dict2): 
        return False
  
    for key in dict1: 
        if key not in dict2: 
            return False
        if isinstance(dict1[key], dict) and isinstance(dict2[key], dict): 
            if not compare_dicts(dict1[key], dict2[key]): 
                return False
        elif dict1[key] != dict2[key]: 
            return False
  
    return True


def get_test_directory(parameters, test_string):
    '''
    Prepares the path string for the directory being worked on.
    '''
    base_dir = parameters['file_structure']['base_directory']
    det_dir = parameters['file_structure']['detection_directory']
    trk_dir = parameters['file_structure']['tracking_directory']
    lgr_dir = parameters['file_structure']['lgr_directory']
    out_dir = parameters['file_structure']['output_directory']
    
    if test_string == "detection_directory":
        test_directory = os.path.join(base_dir, det_dir)
    elif test_string == "tracking_directory":
        test_directory = os.path.join(base_dir, det_dir, trk_dir)
    elif test_string == "lgr_directory":
        test_directory = os.path.join(base_dir, det_dir, trk_dir, lgr_dir)
    elif test_string == "output_directory":
        test_directory = os.path.join(base_dir, det_dir, trk_dir, lgr_dir, out_dir)
        
    return test_directory


def remove_version(s):
    return re.sub(r'_v\d+$', '', s)


def compare_parameters(parameters, test_string, compare_set, iter=0):
    '''
    Recursive function to check the parameters at each step of the process.
    
    If parameters do not exist in any child folder, a new folder will be created
    and computations performed.  
    
    Inputs:
        parameters: all parameters for the computation.
        test_string: string for the level being tested.
        compare_set: string used for comparing sub-parameters.
        iter: index used for recursion.
        
    #TODO
    1. When multiple versions, get ..._v0_v1.  Need to change to get ..._v1 only.
    2. When parameters from a subdirectory have changed, need to ensure that those parameters 
        are used rather than the baseline parameters from a first test.  Compare parameters with
        parameter sets inside each folder.  
    3. Should perform calculations when no saved data exists.  
    '''    
    # identify the test director
    test_directory = get_test_directory(parameters, test_string)
    
    # preserve parameter file name
    base_name, _ = os.path.splitext(parameters['file_structure']['data_name'])
    parameters_name = f"{base_name}_parameters_{parameters['file_structure']['parameters_id']}.json"
    parameters_path = os.path.join(test_directory, parameters_name)
    
    # If test_directory does not exist, make it and save parameters there
    if not os.path.exists(test_directory):
        # make directory
        os.mkdir(test_directory)
        
        # save
        with open(parameters_path, "w") as outfile:
            json.dump(parameters, outfile)
        
        # Return true to perform computations
        return True
    
    else:
        # check if a parameters file exists in the test_directory
        for file in os.listdir(test_directory):
            _, ext = os.path.splitext(file)
            
            # Don't perform computations if they have already been done
            if ext == '.json':
                # load the parameters from test directory
                with open(os.path.join(test_directory,file), 'r') as f:
                    test_parameters = json.load(f)
                
                # compare sub-parameter sets
                is_same = compare_dicts(parameters[compare_set], 
                                        test_parameters[compare_set])
                
                # return false if they are the same
                if is_same:
                    return False 
                
                # otherwise create a new folder with modified parameters
                else:
                    # get rid of _vd if multiple versions already exist.  
                    version_removed = remove_version(parameters['file_structure'][test_string])
                    
                    # New directory name
                    update = f"{version_removed}_v{iter}"
                    
                    # Update next-level parameters
                    parameters['file_structure'][test_string] = update
                    
                    # check the new directory
                    iter += 1
                    return compare_parameters(parameters, test_string, compare_set, iter=iter)
            
        return True



# ----------------------------------------------------------------------------- #
# Functions for saving data

class MyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return super(MyEncoder, self).default(obj)


def save_detections(data, file_path):
    # parse data
    images = data[0]
    masks = data[1]
    information = data[2]

    # Convert your nested dictionaries into strings
    info_str = [json.dumps(info, cls=MyEncoder) for info in information]

    # Create dataset using xarray
    ds = xr.Dataset(
        {
            'Images': (('image', 'row', 'col', 'rgb'), images),
            'Arrays': (('image', 'row', 'col'), masks),
            'Mask_Info': (('info',), info_str)
        },
        coords={'image': list(range(len(images)))}
    )

    # Save to a netCDF file
    ds.to_netcdf(file_path)


def load_detections(file_path):
    # Load dataset from netCDF file
    ds = xr.open_dataset(file_path)

    # Extract data
    images = ds['Images'].values
    masks = ds['Arrays'].values

    # Convert strings back into dictionaries
    information = [json.loads(info) for info in ds['Mask_Info'].values]
    information = [[v for k, v in dict_info.items()] for dict_info in information]

    return images, masks, information


def save_trajectories(data, file_path):
    dataset = nc.Dataset(file_path, "w", format="NETCDF4")

    # size of the trajectory data
    dim = len(data[0][0].pos[0])
    max_len = max(len(x.pos) for x in data[0])
    n_traj = len(data[0])
    
    # Create dimensions
    pos_dim = dataset.createDimension("pos_dim", dim)
    len_dim = dataset.createDimension("len_dim", max_len)  
    traj_dim = dataset.createDimension("traj_dim", n_traj)
    
    # Organize trajectory data into arrays
    data_arrays = []
    for i, traj_list in enumerate(data):
        pos_array = np.nan * np.ones((n_traj, max_len, dim))
        t_array = np.nan * np.ones((n_traj, max_len))
        for j, traj in enumerate(traj_list):
            traj_len = len(traj.t)
            pos_array[j,:traj_len,:] = traj.pos
            t_array[j,:traj_len] = traj.t
        
        # Create variables 
        if i == 0: 
            pos_var = dataset.createVariable(f"sensor_pos_var", "f4", (f"traj_dim", f"len_dim", f"pos_dim"))
            t_var = dataset.createVariable(f"sensor_t_var", "f4", (f"traj_dim", f"len_dim"))
            
        elif i == 1:
            pos_var = dataset.createVariable(f"world_pos_var", "f4", (f"traj_dim", f"len_dim", f"pos_dim"))
            t_var = dataset.createVariable(f"world_t_var", "f4", (f"traj_dim", f"len_dim"))  
        
        # Save data into variables
        pos_var[:] = pos_array
        t_var[:] = t_array
    
    dataset.close()


def load_trajectories(file_path):
    dataset = nc.Dataset(file_path, "r")

    # Load sensor data
    sensor_pos_var = dataset.variables["sensor_pos_var"][:]
    sensor_t_var = dataset.variables["sensor_t_var"][:]

    # Load world data
    world_pos_var = dataset.variables["world_pos_var"][:]
    world_t_var = dataset.variables["world_t_var"][:]

    # Convert loaded data to lists of trajectory objects
    data = []  
    for pos_var, t_var in [(sensor_pos_var, sensor_t_var), (world_pos_var, world_t_var)]:
        traj_list = []
        for i in range(pos_var.shape[0]):
            pos = pos_var[i][~np.isnan(pos_var[i]).all(axis=1)]
            t = t_var[i][~np.isnan(t_var[i])]
            traj = tr.SimpleParticle(pos=pos, time=t, idx=i)  
            traj_list.append(traj)
        data.append(traj_list)

    return data


def save_regression(data, file_path):
    
    df = data
    
    def pad_arrays(arrays, pad_value=np.nan):
        # Ensure all elements are ndarrays, even if they are scalars
        max_dims = max(array.ndim for array in arrays)
        arrays = [np.array(a, ndmin=max_dims) for a in arrays]
        
        # Compute the max shape by inspecting all arrays
        max_shape = tuple(max(sizes) for sizes in zip(*[a.shape for a in arrays]))
        
        padded_arrays = []
        for arr in arrays:
            new_arr = np.full(max_shape, pad_value, dtype=arr.dtype)
            
            # Generate slices for existing dimensions and use them to assign values
            slices = tuple(slice(dim_size) for dim_size in arr.shape)
            new_arr[slices] = arr
            
            # Add the padded array to the list
            padded_arrays.append(new_arr)
        
        return padded_arrays
    
    # Convert the DataFrame to an xarray Dataset
    data_vars = {}

    for col in df.columns:
        
        arrays = [np.array(arr) for arr in df[col].tolist()]
        padded_arrays = pad_arrays(arrays)
        stacked_data = np.array(padded_arrays)

        if col == 'time':
            data_vars[col] = xr.DataArray(stacked_data, dims=['index'])
            
        elif col == 'inframe':
            dims = ['index'] + ['particle_number']
            data_vars[col] = xr.DataArray(stacked_data, dims=dims)
            
        elif col == 'valid':
            dims = ['index'] + ['particle_number']
            data_vars[col] = xr.DataArray(stacked_data, dims=dims)
            
        elif col == 'indices':
            dims = ['index'] + ['particle_number']
            data_vars[col] = xr.DataArray(stacked_data, dims=dims)
            
        elif col == 'positions':
            dims = ['index'] + ['particle_number', 'dim_0']
            data_vars[col] = xr.DataArray(stacked_data, dims=dims)
            
        elif col == 'KNN':
            dims = ['index'] + ['particle_number', 'KNN_max']
            data_vars[col] = xr.DataArray(stacked_data, dims=dims)
            
        elif col == 'relF':
            dims = ['index'] + ['dim_0', 'dim_1', 'particle_number']
            data_vars[col] = xr.DataArray(stacked_data, dims=dims)
            
        elif col == 'L':
            dims = ['index'] + ['dim_0', 'dim_1', 'particle_number']
            data_vars[col] = xr.DataArray(stacked_data, dims=dims)
            
        elif col == 'vorticity':
            dims = ['index'] + ['particle_number']
            data_vars[col] = xr.DataArray(stacked_data, dims=dims)
            
        elif col == 'C':
            dims = ['index'] + ['dim_0', 'dim_1', 'particle_number']
            data_vars[col] = xr.DataArray(stacked_data, dims=dims)
            
        elif col == 'ftle':
            dims = ['index'] + ['particle_number']
            data_vars[col] = xr.DataArray(stacked_data.squeeze(), dims=dims)
        
        elif col == 'lavd':
            dims = ['index'] + ['particle_number']
            data_vars[col] = xr.DataArray(stacked_data.squeeze(), dims=dims)
            
        elif col == 'dra':
            dims = ['index'] + ['particle_number']
            data_vars[col] = xr.DataArray(stacked_data.squeeze(), dims=dims)
            
        elif col == 'ftq':
            dims = ['index'] + ['particle_number']
            data_vars[col] = xr.DataArray(stacked_data.squeeze(), dims=dims)

    # Now create the Dataset
    ds = xr.Dataset(data_vars)

    # Write the dataset to a NetCDF file
    ds.to_netcdf(file_path)


def load_regression(file_path):
    ds = xr.open_dataset(file_path)
    
    data_dict = {}
    for var_name, data_array in ds.data_vars.items():
        if 'particle_number' in data_array.dims:
            # Reshape the data back to its original form
            # The exact reshaping will depend on the specific structure desired
            data_list = data_array.values.tolist()
            temp_arr = np.array([elem[0] if isinstance(elem, list) and len(elem) == 1 else elem for elem in data_list])
            data_dict[var_name] = [temp_arr[i] for i in range(temp_arr.shape[0])]
        else:
            data_dict[var_name] = data_array.values
            
    df_reconstructed = pd.DataFrame(data_dict)
    
    return df_reconstructed

    
