import MDAnalysis as mda
from copy import deepcopy
import numpy as np
import numba
from scipy.spatial import distance_matrix
import matplotlib.pyplot as plt

import numba as nb
import numpy as np
from numba.types import float64, int64

from MDAnalysis.analysis import distances

from tqdm.notebook import tqdm


@nb.jit(nopython=True, fastmath=True, error_model='numpy', cache=True)
def distance_pbc(pos1, pos2, box):
    """
    Calculate distance between two points under periodic boundary conditions.
    
    Args:
        pos1: numpy array of shape (3,) for first position
        pos2: numpy array of shape (3,) for second position
        box: numpy array of shape (3,) for box dimensions
        
    Returns:
        float: Minimum distance between points considering PBC
    """
    # Calculate vector between positions
    dr = pos2 - pos1
    
    # Apply periodic boundary conditions
    dr = dr - box * np.floor(dr / box + 0.5)
    
    # Calculate distance
    return np.sqrt(np.sum(dr * dr))

@nb.jit(nopython=True, fastmath=True, error_model='numpy', cache=True)
def vec_pbc(pos1, pos2, box):
    """
    Calculate distance between two points under periodic boundary conditions.
    
    Args:
        pos1: numpy array of shape (3,) for first position
        pos2: numpy array of shape (3,) for second position
        box: numpy array of shape (3,) for box dimensions
        
    Returns:
        float: Minimum distance between points considering PBC
    """
    # Calculate vector between positions
    dr = pos2 - pos1
    
    # Apply periodic boundary conditions
    dr = dr - box * np.floor(dr / box + 0.5)
    
    # Calculate distance
    return dr

@nb.jit(nopython=True, fastmath=True, error_model='numpy', cache=True)
def distance_matrix_pbc(positions, box):
    """
    Calculate all pairwise distances between atoms under PBC.
    
    Args:
        positions: numpy array of shape (n_atoms, 3) for all positions
        box: numpy array of shape (3,) for box dimensions
        
    Returns:
        numpy array of shape (n_atoms, n_atoms) with distances
    """
    n_atoms = len(positions)
    dist_matrix = np.zeros((n_atoms, n_atoms))
    
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            dist = distance_pbc(positions[i], positions[j], box)
            dist_matrix[i, j] = dist
            dist_matrix[j, i] = dist
            
    return dist_matrix

