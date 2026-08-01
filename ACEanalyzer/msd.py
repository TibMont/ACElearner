import MDAnalysis as mda
from copy import deepcopy
import numpy as np
import numba
from scipy.spatial import distance_matrix
import matplotlib.pyplot as plt
from collections import defaultdict, deque

import numba as nb
import numpy as np
from numba.types import float64, int64

from MDAnalysis.analysis import distances

from tqdm.notebook import tqdm

@numba.njit
def get_real_coords(box, positions, oldpos):
    halfvec = np.array([0.5, 0.5, 0.5])
    for i in range(len(positions)):
        diff = positions[i] - oldpos[i]
        nvec = (diff / box) + halfvec * np.sign(diff)
        nvecint = nvec
        for j in range(3):
            nvecint[j] = int(nvecint[j])
        shift = box * nvecint
        diff = diff - shift
        positions[i] = oldpos[i] + diff
    return positions

@numba.njit
def shift_com(positions, diff):
    for i in range(len(positions)):
        positions[i] = positions[i] - diff
    return positions

#ToDO: use atom masses here
@numba.njit
def com(pos, b=20):
    #com = (np.sum(pos[0:b]*28.08, axis=0)+np.sum(pos[b:]*16.00, axis=0))/(b*28.08+2*b*16)
    com = np.sum(pos, axis=0)/pos.shape[0]
    return com

@nb.njit
def make_molecules_whole_numba(positions, bonds, box_size):
    """
    Numba-safe version of unwrapping molecules to make them whole in periodic boundary conditions.

    Parameters:
        positions (np.ndarray): Array of shape (N, 3) with atomic positions.
        bonds (np.ndarray): Array of shape (M, 2) with bonded atom index pairs.
        box_size (np.ndarray): Lengths of the box in x, y, z directions.

    Returns:
        np.ndarray: New positions with molecules made whole.
    """
    N = positions.shape[0]
    positions = positions.copy()
    new_positions = positions.copy()
    box_size = box_size.astype(np.float64)
    inv_box = 1.0 / box_size

    # --- Build adjacency list ---
    # Find max number of neighbors per atom
    max_neighbors = 0
    neighbor_counts = np.zeros(N, dtype=np.int64)
    for b in range(bonds.shape[0]):
        i, j = bonds[b]
        neighbor_counts[i] += 1
        neighbor_counts[j] += 1
        if neighbor_counts[i] > max_neighbors:
            max_neighbors = neighbor_counts[i]
        if neighbor_counts[j] > max_neighbors:
            max_neighbors = neighbor_counts[j]

    # Fixed-size adjacency array, -1 means empty
    adjacency = -1 * np.ones((N, max_neighbors), dtype=np.int64)
    temp_counts = np.zeros(N, dtype=np.int64)
    for b in range(bonds.shape[0]):
        i, j = bonds[b]
        adjacency[i, temp_counts[i]] = j
        temp_counts[i] += 1
        adjacency[j, temp_counts[j]] = i
        temp_counts[j] += 1

    # --- BFS traversal to unwrap molecules ---
    visited = np.zeros(N, dtype=np.bool_)
    queue = np.zeros(N, dtype=np.int64)  # preallocate queue
    for root in range(N):
        if visited[root]:
            continue
        # Initialize queue
        head = 0
        tail = 0
        queue[tail] = root
        tail += 1
        visited[root] = True

        while head < tail:
            current = queue[head]
            head += 1

            # Loop over neighbors
            for n in range(max_neighbors):
                neighbor = adjacency[current, n]
                if neighbor == -1:
                    continue
                if visited[neighbor]:
                    continue

                # Apply minimum image convention
                delta = new_positions[neighbor] - new_positions[current]
                delta -= box_size * np.round(delta * inv_box)
                new_positions[neighbor] = new_positions[current] + delta

                visited[neighbor] = True
                queue[tail] = neighbor
                tail += 1

    return new_positions

@numba.njit
def get_real_coords(box, positions, oldpos):
    halfvec = np.array([0.5, 0.5, 0.5])
    for i in range(len(positions)):
        diff = positions[i] - oldpos[i]
        nvec = (diff / box) + halfvec * np.sign(diff)
        nvecint = nvec
        for j in range(3):
            nvecint[j] = int(nvecint[j])
        shift = box * nvecint
        diff = diff - shift
        positions[i] = oldpos[i] + diff
    return positions

@numba.njit
def shift_com(positions, diff):
    for i in range(len(positions)):
        positions[i] = positions[i] - diff
    return positions

#ToDO: use atom masses here
@numba.njit
def com(pos, b=20):
    #com = (np.sum(pos[0:b]*28.08, axis=0)+np.sum(pos[b:]*16.00, axis=0))/(b*28.08+2*b*16)
    com = np.sum(pos, axis=0)/pos.shape[0]
    return com

@nb.njit
def make_molecules_whole_numba(positions, bonds, box_size):
    """
    Numba-safe version of unwrapping molecules to make them whole in periodic boundary conditions.

    Parameters:
        positions (np.ndarray): Array of shape (N, 3) with atomic positions.
        bonds (np.ndarray): Array of shape (M, 2) with bonded atom index pairs.
        box_size (np.ndarray): Lengths of the box in x, y, z directions.

    Returns:
        np.ndarray: New positions with molecules made whole.
    """
    N = positions.shape[0]
    positions = positions.copy()
    new_positions = positions.copy()
    box_size = box_size.astype(np.float64)
    inv_box = 1.0 / box_size

    # --- Build adjacency list ---
    # Find max number of neighbors per atom
    max_neighbors = 0
    neighbor_counts = np.zeros(N, dtype=np.int64)
    for b in range(bonds.shape[0]):
        i, j = bonds[b]
        neighbor_counts[i] += 1
        neighbor_counts[j] += 1
        if neighbor_counts[i] > max_neighbors:
            max_neighbors = neighbor_counts[i]
        if neighbor_counts[j] > max_neighbors:
            max_neighbors = neighbor_counts[j]

    # Fixed-size adjacency array, -1 means empty
    adjacency = -1 * np.ones((N, max_neighbors), dtype=np.int64)
    temp_counts = np.zeros(N, dtype=np.int64)
    for b in range(bonds.shape[0]):
        i, j = bonds[b]
        adjacency[i, temp_counts[i]] = j
        temp_counts[i] += 1
        adjacency[j, temp_counts[j]] = i
        temp_counts[j] += 1

    # --- BFS traversal to unwrap molecules ---
    visited = np.zeros(N, dtype=np.bool_)
    queue = np.zeros(N, dtype=np.int64)  # preallocate queue
    for root in range(N):
        if visited[root]:
            continue
        # Initialize queue
        head = 0
        tail = 0
        queue[tail] = root
        tail += 1
        visited[root] = True

        while head < tail:
            current = queue[head]
            head += 1

            # Loop over neighbors
            for n in range(max_neighbors):
                neighbor = adjacency[current, n]
                if neighbor == -1:
                    continue
                if visited[neighbor]:
                    continue

                # Apply minimum image convention
                delta = new_positions[neighbor] - new_positions[current]
                delta -= box_size * np.round(delta * inv_box)
                new_positions[neighbor] = new_positions[current] + delta

                visited[neighbor] = True
                queue[tail] = neighbor
                tail += 1

    return new_positions

def make_molecules_whole(positions, bonds, box_size):
    """
    Unwrap molecules to make them whole in periodic boundary conditions.

    Parameters:
        positions (np.ndarray): Array of shape (N, 3) with atomic positions.
        bonds (list of tuples): List of bonded atom index pairs [(i, j), ...].
        box_size (array-like): Lengths of the box in x, y, z directions.

    Returns:
        np.ndarray: New positions with molecules made whole.
    """
    positions = np.asarray(positions, dtype=float)
    box_size = np.asarray(box_size, dtype=float)
    inv_box = 1.0 / box_size

    # Create adjacency list

    adjacency = defaultdict(list)
    for i, j in bonds:
        adjacency[i].append(j)
        adjacency[j].append(i)

    visited = np.zeros(len(positions), dtype=bool)
    new_positions = positions.copy()

    for root in range(len(positions)):
        if visited[root]:
            continue
        queue = deque([root])
        visited[root] = True

        while queue:
            current = queue.popleft()
            for neighbor in adjacency[current]:
                if visited[neighbor]:
                    continue
                delta = new_positions[neighbor] - new_positions[current]
                # Apply minimum image convention
                delta -= box_size * np.round(delta * inv_box)
                new_positions[neighbor] = new_positions[current] + delta
                visited[neighbor] = True
                queue.append(neighbor)

    return new_positions

@numba.njit
def msd(positions, skip=10):
    len_traj = len(positions)
    dist = np.arange(1,len_traj)

    msd = np.zeros(len_traj-1)

    for i in range(len_traj-1):
        if i%100 == 0:
            print(i)
        d = dist[i]
        c = 0
        for j in range(0, len_traj-d, skip):
            pos1 = positions[j]
            pos2 = positions[j+d]
            msd[d-1] += np.mean((pos1-pos2)**2)
            c+=1
        msd[d-1] /= c
        
    return dist, msd

#ToDO: Use atom masses here
def calc_msd(positions, dimensions, bonds, n=100, skip_frames=10):
    positions_com = []
    com_list = []
    # Access positions and iterate through frames
    print('Unwrapping', flush=True)
    oldpos = positions[0]
    for i in tqdm(range(len(positions))):
        pos = positions[i].copy()
        pos = make_molecules_whole(pos, bonds, dimensions[i][:3])
        pos = get_real_coords(dimensions[i][:3], pos, oldpos)
        oldpos = pos.copy()
        com_ace = com(pos)
        com_list.append(com_ace)
        pos = shift_com(pos, com_ace)
        positions_com.append(pos)
        # Analyze positions here

    max_frames = len(positions_com)

    len_traj = len(positions)
    dist_ace = np.logspace(np.log10(1),np.log10(max_frames-1), n, dtype=int)
    print(dist_ace.shape)
    #dist_ace = np.arange(1,len_traj)
    
    msd_ace = np.zeros_like(dist_ace)
    print('Calculate MSD', flush=True)

    for k in tqdm(range(len(dist_ace))):
        d = dist_ace[k]
        #if k%10 == 0:
        #    print(k, d)
        c = 0
        for j in range(0, len_traj-d, skip_frames):
            pos1 = positions_com[j]
            pos2 = positions_com[j+d]
            msd_ace[k] += np.mean(np.sum((pos1-pos2)**2, axis=1))
            c+=1
        try:
            msd_ace[k] /= c
        except:
            print(k, c)

    return dist_ace, msd_ace