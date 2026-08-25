

import numpy as np
from scipy.ndimage.filters import median_filter, gaussian_filter1d

# --------------------------------------------------------------------------#
# Local Particle Class
# --------------------------------------------------------------------------#

'''
Particle class for studying debris-laden flows.  
'''
class Trajectory:
    
    def __init__(self, pos, time, template=None, kNN=None):
        
        self.pos = [pos]          # The position of the particle centroid at initialization
        self.t = [time]           # The global timestep at initialization
        self.template = template  # The shape of the particle at initialization
        self.kNN = [kNN]          # the k 
    
    '''
    Update particle trajectory
    '''
    def update(self, pos, time, template=None, kNN=None):
        
        self.pos.append(pos)
        self.t.append(time)
        self.template = template 
        self.kNN.append(kNN) 
        
        
class ParticleMap:
    
    def __init__(self, trajectory_list=[]):
        self.trajectories = trajectory_list

class trajectory:
    
    def __init__(self, pos, t, idx=[], vel=[]):
        
        self.idx = idx
        self.pos = [pos]
        self.t = [t]
        self.vel = [vel] 
        
    def update(self, pos, t, vel=[]):
        
        self.pos.append(pos)
        self.t.append(t)
        self.vel.append(vel)
        
    def smooth(self, params):
        
        pos = np.array(self.pos)
        
        # get x and y separately
        x = pos[:,0]
        y = pos[:,1]
        
        # median filtering
        if params["median_filter"]:
            median_size = int(np.min((params["median_filter"],len(self.pos))))
            
            # filter x and y separately
            x = median_filter(x, median_size, mode="nearest")
            y = median_filter(y, median_size, mode="nearest")
        
        # gaussian filtering
        if params["gaussian_filter"]:
            gauss_size = int(np.min((params["gaussian_filter"],len(self.pos))))
            
            # filter x and y separately
            x = gaussian_filter1d(x, gauss_size, mode="nearest")
            y = gaussian_filter1d(y, gauss_size, mode="nearest")
        
        # stitch position back together.
        arr = np.array([x, y]).T
        self.pos = list(arr)
        
        
        
        
        
class SimpleParticle:
    
    def __init__(self, pos, time, idx=[], vel=[]) -> None:
        
        # Set Attributes
        self.idx = idx              # Particle Index Number
        self.t = np.array(time)     # vector of times of snapshots
        self.pos = np.array(pos)    # vector of locations of the particle
        self.vel = np.array(vel)    # vector of particle velocities
        
    def update(self, pos, time, vel=None):
        
        # Update time and position
        self.pos = np.append(self.pos, pos, axis=0)
        self.t = np.vstack((self.t, time))
        if not vel is None:
            self.vel = np.append(self.vel, vel, axis=0)
            
    def computeVelocity(self):
        
        dt = np.gradient(self.t)
        
        self.pos = np.array(self.pos)
        
        # calculate velocity in x
        dx = np.gradient(self.pos[:,0])
        vx = dx / dt
        
        # calculate velocity in y
        dy = np.gradient(self.pos[:,1])
        vy = dy / dt
        
        # store with the same shape as pos
        self.vel = np.vstack((vx, vy)).T
        self.velmag = np.linalg.norm(self.vel, axis=1)

    def smooth(self, params):
        
        pos = np.array(self.pos)
        
        # get x and y separately
        x = pos[:,0]
        y = pos[:,1]
        
        # median filtering
        if params["median_filter"]:
            median_size = int(np.min((params["median_filter"],len(self.pos))))
            
            # filter x and y separately
            x = median_filter(x, median_size, mode="nearest")
            y = median_filter(y, median_size, mode="nearest")
        
        # gaussian filtering
        if params["gaussian_filter"]:
            gauss_size = int(np.min((params["gaussian_filter"],len(self.pos))))
            
            # filter x and y separately
            x = gaussian_filter1d(x, gauss_size, mode="nearest")
            y = gaussian_filter1d(y, gauss_size, mode="nearest")
        
        # stitch position back together.
        arr = np.array([x, y]).T
        self.pos = list(arr)