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

#Written with help of Phind
@numba.njit
def calculate_rdf(positions_type1, positions_type2, box_dimensions, dr=0.1, r_max=None, verbose=0):
    """
    Calculate radial distribution function between two types of particles.
    
    Args:
        positions_type1: Array of shape (N1, 3) containing coordinates of first particle type
        positions_type2: Array of shape (N2, 3) containing coordinates of second particle type
        box_dimensions: Tuple/array of length 3 specifying box dimensions (Lx, Ly, Lz)
        dr: Bin size for histogram
        r_max: Maximum distance to calculate RDF (default: half of smallest box dimension)
    
    Returns:
        r: Array of distances
        g_r: Radial distribution function values
    """
    if r_max is None:
        r_max = min(box_dimensions) / 2
    
    # Create histogram bins
    r_edges = np.arange(0, r_max + dr, dr)
    r_centers = (r_edges[:-1] + r_edges[1:]) / 2
    
    # Initialize histogram
    rdf = np.zeros(len(r_centers))
    
    # Calculate RDF
    n_type1 = len(positions_type1)
    n_type2 = len(positions_type2)
    volume = np.prod(box_dimensions)
    
    for pos_i in positions_type1:
        # Vectorize distance calculation with PBC
        diff = positions_type2 - pos_i
        
        # Apply minimum image convention using modulo operation
        # This ensures proper wrapping in each dimension separately
        diff = np.abs(diff - box_dimensions * np.floor(diff/box_dimensions + 0.5))
        
        # Calculate Euclidean distances
        distances = np.sqrt(np.sum(diff**2, axis=1))
        
        # Count pairs in bins
        hist, _ = np.histogram(distances, bins=r_edges)
        rdf += hist
    
    # Normalize RDF
    shell_volumes = 4 * np.pi * r_centers**2 * dr
    ideal_pairs = n_type1 * n_type2 * shell_volumes / volume
    g_r = rdf / ideal_pairs
    
    # Debug information
    if verbose > 2:
        print(f"\nNormalization details:")
        print(f"Ideal pairs per shell: {ideal_pairs[5:]}")
        print(f"Actual pairs per shell: {rdf[5:]}")
        print(f"g(r) per shell: {g_r[5:]}")
    
    return r_centers, g_r

#Written with help of Phind
@numba.njit
def calculate_rdf_1p(positions, box_dimensions, dr=0.1, r_max=None, verbose=0):
    """
    Calculate radial distribution function for single particle type.
    
    Args:
        positions: Array of shape (N, 3) containing coordinates of particles
        box_dimensions: Tuple/array of length 3 specifying box dimensions (Lx, Ly, Lz)
        dr: Bin size for histogram
        r_max: Maximum distance to calculate RDF (default: half of smallest box dimension)
    
    Returns:
        r: Array of distances
        g_r: Radial distribution function values
    """
    if r_max is None:
        r_max = min(box_dimensions) / 2
    
    # Create histogram bins
    r_edges = np.arange(0.0, r_max + dr, dr)
    r_centers = (r_edges[:-1] + r_edges[1:]) / 2
    
    # Initialize histogram
    rdf = np.zeros(len(r_centers))
    
    # Calculate RDF
    n_particles = len(positions)
    volume = np.prod(box_dimensions)
    
    # Skip self-pairs by starting inner loop from i+1
    for i, pos_i in enumerate(positions[:-1]):
        # Vectorize distance calculation with PBC
        diff = positions[i+1:] - pos_i
        
        # Apply minimum image convention for each dimension separately
        diff = np.abs(diff - box_dimensions * np.floor(diff/box_dimensions + 0.5))
        
        # Calculate Euclidean distances
        distances = np.sqrt(np.sum(diff**2, axis=1))
        
        # Count pairs in bins
        hist, _ = np.histogram(distances, bins=r_edges)
        rdf += hist
    
    # Normalize RDF
    shell_volumes = 4 * np.pi * r_centers**2 * dr
    ideal_pairs = (n_particles * (n_particles - 1)) / 2 * shell_volumes / volume
    g_r = rdf / ideal_pairs
    # Debug information
    if verbose > 2:
        print(f"\nNormalization details:")
        print(f"Ideal pairs per shell: {ideal_pairs[:5]}")
        print(f"Actual pairs per shell: {rdf[:5]}")
    
    return r_centers, g_r

@numba.njit
def calculate_rdf_1p_exclude_mol(positions, box_dimensions, mol_ids, dr=0.1, r_max=None, verbose=0):
    if r_max is None:
        r_max = min(box_dimensions)

    # histogram
    r_edges = np.arange(0.0, r_max + dr, dr)
    r_centers = (r_edges[:-1] + r_edges[1:]) / 2
    rdf = np.zeros(len(r_centers))

    n_particles = len(positions)
    volume = box_dimensions[0] * box_dimensions[1] * box_dimensions[2]

    # Count total inter-molecular pairs
    total_pairs = 0
    for i in range(n_particles - 1):
        for j in range(i + 1, n_particles):
            if mol_ids[i] != mol_ids[j]:
                total_pairs += 1

    if total_pairs == 0:
        raise ValueError("No inter-molecular pairs found!")

    # compute RDF
    for i in range(n_particles - 1):
        pos_i = positions[i]
        id_i = mol_ids[i]

        for j in range(i + 1, n_particles):
            id_j = mol_ids[j]
            if id_i == id_j:
                continue

            diff = positions[j] - pos_i
            for k in range(3):
                diff[k] -= box_dimensions[k] * np.floor(diff[k] / box_dimensions[k] + 0.5)

            r = np.sqrt(diff[0]**2 + diff[1]**2 + diff[2]**2)
            if r < r_max:
                bin_index = int(r / dr)
                rdf[bin_index] += 1

    # Normalize using actual number of inter-molecular pairs
    shell_volumes = 4.0 * np.pi * r_centers**2 * dr
    ideal_pairs = total_pairs * shell_volumes / volume
    g_r = rdf / ideal_pairs

    if verbose > 2:
        print("Total inter-molecular pairs:", total_pairs)
        print("Ideal pairs per shell:", ideal_pairs[:5])
        print("Actual pairs per shell:", rdf[:5])
        print("g(r) per shell:", g_r[:5])

    return r_centers, g_r

import numpy as np
from scipy.spatial import distance


def get_rdf(positions, box_dimensions, mol_ids, dr=0.1, r_max=None, skip=10, ignore_mols = True, verbose=0):
    r_centers = 0
    g_r = 0
    for i in range(0, len(positions), skip):
        if ignore_mols:
            r_centers, g_r_ = calculate_rdf_1p_exclude_mol(positions[i], box_dimensions[i][:3], mol_ids = mol_ids, dr=dr, r_max=r_max, verbose=verbose)
        else: 
            r_centers, g_r_ = calculate_rdf_1p(positions[i], box_dimensions[i][:3], dr=dr, r_max=r_max, verbose=verbose)
        g_r += g_r_
    
    g_r /= len(positions)/skip

    return r_centers, g_r