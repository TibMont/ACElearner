import numpy as np
import pandas as pd
import re

import multiprocessing
from copy import deepcopy

import MDAnalysis as mda
from tqdm.notebook import tqdm

#Written by ChatGPT
def extract_thermo_from_lammps_log(log_file_path):
    """
    Extracts thermo data blocks from a LAMMPS log file.

    Parameters:
        log_file_path (str): Path to the LAMMPS log file.

    Returns:
        List[pd.DataFrame]: A list of pandas DataFrames, one per thermo section.
    """
    thermo_blocks = []
    with open(log_file_path, 'r') as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        
        # Detect start of a thermo block by matching known keywords
        if re.match(r'^Step(\s+\w+)+$', line):
            headers = line.split()
            data_lines = []
            i += 1

            # Read until next blank line or non-data line
            while i < len(lines):
                data_line = lines[i].strip()
                if data_line == '' or re.match(r'^[a-zA-Z]', data_line):  # end of data
                    break
                if re.match(r'^[-+]?[0-9]', data_line):  # data line starts with number
                    data_lines.append(data_line)
                i += 1

            # Convert to DataFrame
            if data_lines:
                try:
                    data = [list(map(float, l.split())) for l in data_lines]
                    df = pd.DataFrame(data, columns=headers)
                    thermo_blocks.append(df)
                except Exception as e:
                    print(f"Warning: Failed to parse block with headers: {headers}")
        else:
            i += 1

    return thermo_blocks

def read_trajectory_lmp(filename, skip=1, max_frames=10000, notebook=False):
    # Load trajectory with data file
    print('Create universe')
    u = mda.Universe(filename, format="LAMMPSDUMP")
    print('Universe created')
    ts = u.trajectory
   
    
    # Get specific information
    num_atoms = len(u.atoms)
    box_dimensions = []
    time_step = ts.time
    types = u.atoms.types
    
    positions = []
    # Access positions and iterate through frames
    
    oldpos = ts[0].positions
    n_frames = len(u.trajectory)
    n_frames_max = min(n_frames, max_frames)
    print('Number of frames: ', n_frames)
    print('Iterating through frames')
    if notebook:
        for i in tqdm(range(0, n_frames_max, skip)):
            #if i%1000 == 0:
            #    print(i)
            ts = u.trajectory[i]
            pos = deepcopy(ts.positions)
            positions.append(pos)
            box_dimensions.append(deepcopy(u.dimensions))
            # Analyze positions here
    else:
        for i in tqdm(range(0, n_frames_max, skip)):
            #if i%1000 == 0:
            #    print(i)
            ts = u.trajectory[i]
            pos = deepcopy(ts.positions)
            positions.append(pos)
            box_dimensions.append(deepcopy(u.dimensions))

    positions = np.array(positions)
    box_dimensions = np.array(box_dimensions)
    print('Finished reading')

    return positions, types, box_dimensions, time_step

import os 
import numpy as np
import pandas as pd

#Written by ChatGPT
def read_lammpstrj(filename, every_n_frames=1, max_frames=None):
    """
    Read a LAMMPS trajectory file and return a DataFrame where each row represents a frame.

    Each row contains:
        - timestep (int)
        - num_atoms (int)
        - box_bounds (3, 2) array: [[xlo, xhi], [ylo, yhi], [zlo, zhi]]
        - ids (N,) array
        - types (N,) array
        - positions (N, 3) array
        - forces (N, 3) array
        - other atom properties (each (N,) array)

    Parameters:
    - filename (str): Path to the .lammpstrj file.
    - every_n_frames (int): Read every n-th frame.
    - max_frames (int or None): Stop after reading this many frames.

    Returns:
    - df (pd.DataFrame): One row per frame.
    - properties (list): Atom properties as listed in the file.
    """
    frames = []
    properties = []
    frame_index = 0
    frame_count = 0

    with open(filename, 'r') as f:
        while True:
            line = f.readline()
            if not line:
                break  # EOF

            if "ITEM: TIMESTEP" in line:
                timestep = int(f.readline().strip())

                f.readline()  # ITEM: NUMBER OF ATOMS
                num_atoms = int(f.readline().strip())

                f.readline()  # ITEM: BOX BOUNDS
                box_bounds = []
                for _ in range(3):
                    bounds_line = f.readline().strip().split()
                    box_bounds.append([float(bounds_line[0]), float(bounds_line[1])])
                box_bounds = np.array(box_bounds)

                # Read atom properties line
                atom_header = f.readline().strip()
                if not atom_header.startswith("ITEM: ATOMS"):
                    raise ValueError(f"Expected 'ITEM: ATOMS', found: {atom_header}")
                properties = atom_header.split()[2:]
                prop_indices = {p: i for i, p in enumerate(properties)}

                if frame_index % every_n_frames == 0:
                    # Read atom data
                    atom_data = []
                    for _ in range(num_atoms):
                        values = f.readline().strip().split()
                        atom_data.append([float(v) for v in values])
                    atom_data = np.array(atom_data)

                    # Sort by ID
                    if 'id' not in prop_indices:
                        raise ValueError("Missing 'id' column — required for sorting.")
                    sort_idx = np.argsort(atom_data[:, prop_indices['id']])
                    atom_data = atom_data[sort_idx]

                    # Extract columns
                    ids = atom_data[:, prop_indices['id']].astype(int)

                    types = atom_data[:, prop_indices['type']].astype(int) if 'type' in prop_indices else None

                    positions = (
                        np.stack([
                            atom_data[:, prop_indices['x']],
                            atom_data[:, prop_indices['y']],
                            atom_data[:, prop_indices['z']]
                        ], axis=1)
                        if all(k in prop_indices for k in ['x', 'y', 'z']) else None
                    )

                    forces = (
                        np.stack([
                            atom_data[:, prop_indices['fx']],
                            atom_data[:, prop_indices['fy']],
                            atom_data[:, prop_indices['fz']]
                        ], axis=1)
                        if all(k in prop_indices for k in ['fx', 'fy', 'fz']) else None
                    )

                    # Other properties
                    exclude_keys = {'id', 'type', 'x', 'y', 'z', 'fx', 'fy', 'fz'}
                    other = {}
                    for key, idx in prop_indices.items():
                        if key not in exclude_keys:
                            other[key] = atom_data[:, idx]

                    # Build frame dictionary
                    row = {
                        'timestep': timestep,
                        'num_atoms': num_atoms,
                        'box_bounds': box_bounds,
                        'ids': ids,
                        'types': types,
                        'positions': positions,
                        'forces': forces,
                    }
                    row.update(other)

                    frames.append(row)

                    frame_count += 1
                    if max_frames is not None and frame_count >= max_frames:
                        break
                else:
                    # Skip atom data
                    for _ in range(num_atoms):
                        f.readline()

                frame_index += 1

    df = pd.DataFrame(frames)
    return df

def read_n_molecules(sim_path):
    """Read number of molecules from a log.lammps file."""
    try:
        with open(sim_path, 'r') as file:
            lines = file.readlines()
            l = int(lines[3].split('equal')[1])
            return l
    except Exception as e:
        print(f"Error reading {sim_path}: {str(e)}")
        return None

def read_simulation_length(sim_path):
    """Read simulation length from a log.lammps file."""
    try:
        with open(sim_path, 'r') as file:
            lines = file.readlines()
            l = int(lines[-32].split('for')[1].split('steps')[0])
            return True, l
    except Exception as e:
        print(f"Error reading {sim_path}: {str(e)}")
        return False, sim_path

def get_n_molecules(path, n_iters, n_sims):
    """Get number of molecules in simulations"""
    # Initialize result array
    sim_len = np.zeros((n_iters))
    
    # Create list of all simulation paths
    sim_paths = []
    for i in range(n_iters):
        j=0
        sim_path = os.path.join(path, f'iter_{i}', 'simulation', f'sim_{j}', 'lammps.in')
        if os.path.isfile(sim_path):
            sim_paths.append(sim_path)
    
    # Use multiprocessing pool to read files in parallel
    with multiprocessing.Pool(processes=None) as pool:
        results = pool.map(read_n_molecules, sim_paths)
        
    # Store results back in the array
    idx = 0
    for i in range(n_iters):
        j=0
        full_sim_path = os.path.join(path, f'iter_{i}', 'simulation', f'sim_{j}', 'lammps.in')
        if os.path.isfile(full_sim_path):
            sim_len[i] = results[idx]
            idx += 1

    return results

def get_simulation_length(path, n_iters, n_sims, sim_dir_name='simulation'):
    """Get length of simulations"""
    
    # Initialize result array
    sim_len = np.zeros((n_iters, n_sims))
    exception_paths = []
    
    # Create list of all simulation paths
    sim_paths = []
    for i in range(n_iters):
        for j in range(n_sims):
            sim_path = os.path.join(path, f'iter_{i}', sim_dir_name, f'sim_{j}', 'log.lammps')
            if os.path.isfile(sim_path):
                sim_paths.append(sim_path)
    
    # Use multiprocessing pool to read files in parallel
    with multiprocessing.Pool(processes=None) as pool:
        results = pool.map(read_simulation_length, sim_paths)
        
        # Store results back in the array
        idx = 0
        for i in range(n_iters):
            for j in range(n_sims):
                full_sim_path = os.path.join(path, f'iter_{i}', 'simulation', f'sim_{j}', 'log.lammps')
                if os.path.isfile(full_sim_path):
                    if results[idx][0]:
                        sim_len[i,j] = results[idx][1]
                    else:
                        sim_len[i,j] = None
                        exception_paths.append(results[idx][1])
                    idx += 1

    mean_sim_len = np.mean(sim_len, axis=1)/2000
    median_sim_len = np.median(sim_len, axis=1)/2000
    std_sim_len = np.std(sim_len, axis=1)/2000
    min_sim_len = np.min(sim_len, axis=1)/2000
    max_sim_len = np.max(sim_len, axis=1)/2000

    result_dict = {
        'data' : sim_len,
        'exception_paths' : exception_paths,
        'mean' : mean_sim_len,
        'median': median_sim_len,
        'std' : std_sim_len,
        'min' : min_sim_len,
        'max' : max_sim_len
    }
    
    return result_dict

def read_pace_metrics_file(path):
    #try:
        lines = np.loadtxt(os.path.join(path, 'test_metrics.txt'), skiprows=1)
        columns = ['ladder', 'cycle', 'iter', 'loss', 'e_loss_contrib', 'f_loss_contrib', 'reg_loss', 'rmse_epa', 'rmse_f_comp',
                   'low_rmse_epa', 'low_rmse_f_comp', 'mae_f_comp', 'low_mae_f_comp', 'nfuncs', 'ncoeffs', 'l1_reg_contrib',
                   'l2_reg_contrib', 'smooth_orth', 'smooth_w1', 'smooth_w2', 'smooth_w3']
        data = pd.DataFrame(lines, columns=columns)
        return data

def get_metric_curve(path, n_iters, key):
    """Get evolution of a metric during active learning process"""
    # Initialize result array
    result_values = np.zeros((n_iters))
    
    # Create list of all simulation paths
    sim_paths = []
    for i in range(n_iters):
        sim_path = os.path.join(path, f'iter_{i}', 'potential')
        if os.path.isdir(sim_path):
            sim_paths.append(sim_path)
    # Use multiprocessing pool to read files in parallel
    with multiprocessing.Pool(processes=None) as pool:
        results = pool.map(read_pace_metrics_file, sim_paths)
    #print(results)
    # Store results back in the array
    idx = 0
    for i in range(n_iters):
        sim_path = os.path.join(path, f'iter_{i}', 'potential')
        if os.path.isdir(sim_path):
            result_values[i] = results[idx][key].iloc[-1]
            idx += 1
    #print(result_values)
    return result_values