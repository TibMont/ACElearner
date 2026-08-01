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

from ACEanalyzer.dist import distance_pbc, vec_pbc, distance_matrix_pbc
from ACEanalyzer.msd import make_molecules_whole_numba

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

def make_bonds(A, B, pos, types, box, cutoff=1.7):
    idx_a = np.where(types==A)[0]
    idx_b = np.where(types==B)[0]
    pos_a = pos[idx_a]
    pos_b = pos[idx_b]
    dist = distances.distance_array(pos_a, pos_b, box=box)
    #dist = np.tril(dist)
    bonds = np.where((dist<cutoff) & (dist!=0))
    bonds = np.array(bonds)
    bonds_idx = np.zeros((len(bonds[1]), 2))

    bonds_idx[:,0] = idx_b[bonds[1]]
    bonds_idx[:,1] = idx_a[bonds[0]]

    bonds_idx = compare_numba(bonds_idx)
    bonds_idx = np.array(bonds_idx, dtype=int)
    
    return bonds_idx, bonds.T

def make_bonds_from_list(A, B, all_bonds, types):
    relevant_bonds = []
    for b in all_bonds:
        if types[b[0]] == A: 
            if types[b[1]] == B:
                relevant_bonds.append(b)
        if types[b[0]] == B: 
            if types[b[1]] == A:
                relevant_bonds.append(b)

    return np.array(relevant_bonds)


@nb.jit(nopython=True, fastmath=True, error_model='numpy', cache=True)
def compare(angles):
    angles_filtered = []
    for angle in angles:
        #print(angle)
        if len(angles_filtered) == 0:
            angles_filtered.append(angle)
        else:
            #print(angles_filtered)
            #print()
            found = False
            for angle_f in angles_filtered:
                c = 0
                for a in angle:
                    if a in angle_f:
                        c+=1 
                #print(angle, angle_f, c)
                if c==len(angle):
                    found = True
            if found == False:
                angles_filtered.append(angle)
    return angles_filtered

@nb.jit(nopython=True, fastmath=True, error_model='numpy', cache=True)
def compare_numba(angles):
    n = angles.shape[0]        # number of angle vectors
    m = angles.shape[1]        # length of each angle vector

    # Preallocate max size; we’ll keep track of how many we actually use
    angles_filtered = np.empty((n, m), dtype=angles.dtype)
    count = 0                 # number of filtered angles stored

    for i in range(n):
        angle = angles[i]
        if count == 0:
            # First element → store directly
            angles_filtered[0] = angle
            count = 1
        else:
            found = False

            # Loop over already-filtered angles
            for j in range(count):
                angle_f = angles_filtered[j]

                # Compare elements manually (Numba-safe)
                c = 0
                for k in range(m):
                    a = angle[k]

                    # Instead of "if a in angle_f"
                    # use an explicit loop (Numba supports this)
                    for q in range(m):
                        if a == angle_f[q]:
                            c += 1
                            break   # match found for a

                # Check condition
                if c == m:
                    found = True
                    break

            # Add new filtered angle
            if not found:
                angles_filtered[count] = angle
                count += 1

    # Return only the used portion
    return angles_filtered[:count]

def make_angles(A, B, C, bonds, types):
    bond1 = make_bonds_from_list(A,B, bonds, types)
    bond2 = make_bonds_from_list(B,C, bonds, types)
    
    #print(bond1)
    #print(bond2)
    angles = []
    for b1 in bond1:
        for b2 in bond2:
            if b1[0] in b2 or b1[1] in b2:
                if len(np.unique(np.concatenate([b1, b2]))) ==3:
                    if b1[0] == b2[1]:
                        angles.append([b2[0], b2[1], b1[1]])
                    if b1[0] == b2[1]:
                        angles.append([b1[1], b1[0], b2[0]])
                    elif b1[0] == b2[0]:
                        angles.append([b1[1], b1[0], b2[1]])
                    elif b1[1] == b2[1]:
                        angles.append([b1[0], b1[1], b2[0]])
                    #else:
                    #    print('Error')
    angles = np.array(angles, dtype=int)
    angles = np.unique(angles, axis=0)
    angles = np.asarray(angles, dtype=int)
    angles_filtered = compare_numba(angles)
    angles_filtered = np.array(angles_filtered, dtype=int)
    return angles_filtered

def make_dihedrals(A, B, C, D, bonds, types):
    angles1 = make_angles(A, B, C, bonds, types)
    angles2 = make_angles(B, C, D, bonds, types)

    dihedrals = []

    for a1 in angles1:
        for a2 in angles2:
            if (a1[0] in a2 and a1[1] in a2) or (a1[2] in a2 and a1[1] in a2):
                if len(np.unique(np.concatenate([a1, a2]))) == 4:
                    if a1[1] == a2[0] and a1[2] == a2[1]:
                        dihedrals.append([a1[0], a1[1], a1[2], a2[2]])
                        continue
                    if a1[1] == a2[2] and a1[2] == a2[1]:
                        dihedrals.append([a1[0], a1[1], a1[2], a2[0]])
                        continue
                    if a1[0] == a2[1] and a1[1] == a2[2]:
                        dihedrals.append([a2[0], a2[1], a2[2], a1[2]])
                        continue
                    if a1[0] == a2[1] and a1[1] == a2[0]:
                        dihedrals.append([a2[2], a2[1], a2[0], a1[2]])
                        continue

    dihedrals = np.array(dihedrals, dtype=int)
    dihedrals = np.unique(dihedrals, axis=0)

    dihedrals_filtered = compare(dihedrals)
    dihedrals_filtered = np.array(dihedrals_filtered, dtype=int)
    return dihedrals_filtered

@nb.jit(nopython=True, fastmath=True, error_model='numpy', cache=True)
def get_bond_dist(A, B, positions, types, box, bonds, r=np.array((1,2), dtype=int), n_bins=100):
    """
    Calculate histogram of bond distances between atoms A and B
    
    Parameters:
    -----------
    A : int
        Type identifier for atom A
    B : int
        Type identifier for atom B
    positions : ndarray
        Array of atomic positions
    types : ndarray
        Array of atom types
    box : ndarray
        Simulation box dimensions
    bonds : ndarray
        Array of bond indices [atom_A_idx, atom_B_idx]
    range : tuple
        Range for histogram (default: (1,2))
    n_bins : int
        Number of histogram bins (default: 100)
    """
    hist = np.zeros(n_bins, dtype=np.float64)
    bin_width = (r[1] - r[0]) / n_bins
    
    for frame in range(len(positions)):
        pos = positions[frame]
        pos = make_molecules_whole_numba(pos, bonds, box[frame][:3])
        # Count occurrences in histogram
        for i in range(len(bonds)):
            bond = bonds[i]
            idx0 = int(bonds[i,0])
            idx1 = int(bonds[i,1])
            pos1 = pos[idx0] 
            pos2 = pos[idx1] 
            #print(pos1, pos2)
            bond_dist = distance_pbc(pos1, pos2, box[frame][:3])
            bin_idx = int((bond_dist - r[0]) / bin_width)
            if 0 <= bin_idx < n_bins:
                hist[bin_idx] += 1
    # Normalize histogram
    norm_factor = np.sum(hist) * bin_width
    if norm_factor > 0:
        hist = hist / norm_factor * n_bins
        
    return hist

@nb.jit(nopython=True, fastmath=True, error_model='numpy', cache=True)
def get_angle_value(angles, positions, bonds, box, r=np.array((0, 180), dtype=int), n_bins=360):
    hist = np.zeros(n_bins, dtype=np.float64)
    bin_width = (r[1] - r[0]) / n_bins

    for frame in range(len(positions)):
        pos = positions[frame]
        pos_new = make_molecules_whole_numba(pos, bonds, box[frame][:3])
        for a in range(len(angles)):
            a1, a2, a3 = angles[a]
            
            v1 = vec_pbc(pos_new[a1], pos_new[a2], box[frame][:3])
            v2 = vec_pbc(pos_new[a2], pos_new[a3], box[frame][:3])
            #print(v1, v2)

            magnitude1 = np.linalg.norm(v1)
            magnitude2 = np.linalg.norm(v2)
            dot_product = np.dot(v1, v2)
            cos_angle = dot_product / (magnitude1 * magnitude2)
            #cos_angle = np.clip(cos_angle, -1.0, 1.0)
            # Convert radians to degrees
            angle_degrees = 180-np.degrees(np.arccos(cos_angle))

            bin_idx = int((angle_degrees - r[0]) / bin_width)
                
            if 0 <= bin_idx < n_bins:
                hist[bin_idx] += 1
    
    # Normalize histogram
    norm_factor = np.sum(hist) * bin_width
    if norm_factor > 0:
        hist = hist / norm_factor * n_bins

    return hist

@nb.jit(nopython=True, fastmath=True, error_model='numpy', cache=False)
def calc_dihedral(pos, box):
    """
    Calculate dihedral angle between four points in 3D space.
    
    Args:
        p1, p2, p3, p4: numpy arrays representing atomic positions
        
    Returns:
        float: Dihedral angle in radians (-π to π)
    """
    # Convert inputs to numpy arrays if they aren't already
    p1, p2, p3, p4 = pos
    p1, p2, p3, p4 = map(np.asarray, [p1, p2, p3, p4])
    
    # Calculate vectors
    b1 = vec_pbc(p2, p1, box[:3])
    b2 = vec_pbc(p3, p2, box[:3])
    b3 = vec_pbc(p4, p3, box[:3])
    
    # Calculate normal vectors
    n1 = np.cross(b1, b2)
    n2 = np.cross(b2, b3)
    
    # Normalize normal vectors
    n1 = n1 / np.linalg.norm(n1)
    n2 = n2 / np.linalg.norm(n2)
    
    # Calculate dihedral angle
    m1 = np.cross(n1, b2)
    x = np.dot(n1, n2)
    y = np.dot(m1, n2)
    
    # Handle numerical instability
    #x = np.clip(x, -1.0, 1.0)
    
    # Return angle in radians (-π to π)
    rad = np.arctan2(y, x)
    return rad

#@nb.jit(nopython=True, fastmath=True, error_model='numpy', cache=True)
def calc_dihedral_degrees(pos, box):
    """Calculate dihedral angle in degrees."""
    rad = calc_dihedral(pos, box)
    return np.degrees(rad)

nb.jit(nopython=True, fastmath=True, error_model='numpy', cache=False)
def get_dihedral_value(dihedrals, positions, bonds, box, r=np.array((-180, 180), dtype=int), n_bins=360):
    hist = np.zeros(n_bins, dtype=np.float64)
    bin_width = (r[1] - r[0]) / n_bins

    for frame in range(len(positions)):
        pos = positions[frame]
        pos = make_molecules_whole_numba(pos, bonds, box[frame][:3])
        for a in range(len(dihedrals)):
            a1, a2, a3, a4 = dihedrals[a]

            p1 = pos[a1]
            p2 = pos[a2]
            p3 = pos[a3]
            p4 = pos[a4]
            
            dihedral_degrees = calc_dihedral_degrees([p1, p2, p3, p4], box[frame][:3])

            bin_idx = int((dihedral_degrees - r[0]) / bin_width)
                
            if 0 <= bin_idx < n_bins:
                hist[bin_idx] += 1
    
    # Normalize histogram
    norm_factor = np.sum(hist) * bin_width
    if norm_factor > 0:
        hist = hist / norm_factor * n_bins

    return hist

