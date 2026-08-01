import numpy as np
import pandas as pd
#import numba as nb
from collections import defaultdict, deque
from MDAnalysis.analysis import distances
from copy import deepcopy
from ase import Atoms


def make_bonds(A, B, pos, types, box, cutoff=1.7):
    """
    Make a bond between atoms of type A and atoms of type B 
    if the distance is smaller than cutoff.
    """
    idx_a = np.where(types==A)[0]
    idx_b = np.where(types==B)[0]
    pos_a = pos[idx_a]
    pos_b = pos[idx_b]
    dist = distances.distance_array(pos_a, pos_b, box=box)

    bonds = np.where((dist<cutoff) & (dist!=0))
    bonds = np.array(bonds)
    bonds_idx = np.zeros((len(bonds[1]), 2))

    bonds_idx[:,0] = idx_b[bonds[1]]
    bonds_idx[:,1] = idx_a[bonds[0]]

    bonds_idx = eliminate_duplicates(bonds_idx)
    bonds_idx = np.array(bonds_idx, dtype=int)
    
    return bonds_idx, bonds.T

def eliminate_duplicates(item_list):
    "Eliminate duplicates of bonds, angles or dihedrals from a list of them"
    items_filtered = []
    for item in item_list:
        if len(items_filtered) == 0:
            items_filtered.append(item)
        else:
            found = False
            for item_f in items_filtered:
                c = 0
                for a in item:
                    if a in item_f:
                        c+=1 
                if c==len(item):
                    found = True
            if found == False:
                items_filtered.append(item)
    return items_filtered

def scale_simulation_box(coords, box_size, scaling_factor, mol_masses):
    """
    Scale a simulation box containing two molecules while preserving intramolecular distances.
    
    Args:
        coords1: First molecule coordinates (shape: (n_atoms, 3))
        coords2: Second molecule coordinates (shape: (n_atoms, 3))
        box_size: Original box dimensions (array of length 3)
        scaling_factor: Factor by which to scale the box
    
    Returns:
        scaled_coords1: Scaled coordinates of first molecule
        scaled_coords2: Scaled coordinates of second molecule
        new_box_size: New box dimensions
    """

    new_box_size = box_size * scaling_factor
    origin = box_size/2
    origin_new = new_box_size/2

    coords_new = []

    for coord, mass in zip(coords, mol_masses):
        
        # Calculate center of mass for each molecule
        weighted_coord = coord * mass[:, np.newaxis]
        com1 = np.sum(weighted_coord, axis=0)/np.sum(mass)

        # Translate molecules to origin
        rel_coords1 = coord - com1
        com1_origin = com1 - origin

        # Calculate new center positions based on original COMs
        new_com1 = com1_origin * scaling_factor
        new_com1 = new_com1 + origin_new
        
        # Translate back to final positions
        scaled_coords1 = rel_coords1 + new_com1

        coords_new.append(scaled_coords1)
    return coords_new, new_box_size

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

def numbers_to_mass(numbers):
    """Infer masses from atomic numbers"""
    masses = np.zeros_like(numbers)
    masses[numbers == 1] = 1
    masses[numbers == 6] = 12
    return masses

def split_to_mols(arr, ind):
    """
    split a snapshot into separate molecules or submolecules given 
    the indices that belong to an atom
    """
    mol_list = []
    for i in range(0, len(ind)):
        a = arr[ind[i]]
        mol_list.append(a)
    return mol_list

import networkx as nx
def find_molecules(bonds):
    """
    Find molecules (connected components) from a list of atom index bonds.

    Parameters:
        bonds (list of tuple): Each tuple represents a bond between two atom indices, e.g. (0, 1)

    Returns:
        tuple:
            - int: Number of molecules (connected components)
            - list of list of int: Each inner list contains atom indices belonging to one molecule
    """
    G = nx.Graph()
    G.add_edges_from(bonds)

    molecules = [sorted(list(component)) for component in nx.connected_components(G)]
    
    return len(molecules), molecules

def volume_scan(atoms, scaling_range, n_data, bond_numbers = [[1,6], [6,6]], bond_cutoffs=[1.8, 1.8], return_individual_mols=False, cell_size_individual=None):
    """
    Perform a volume scan for a given simulation snapshot of similar molecules

    Parameters:
    -----------
    atoms : ase.Atoms object
        Atoms object for which to perform the volume scan.
    scaling_range : list
        Lower and upper range of scaling factors [lower, upper].
    n_data : int
        Number of data points within the given range.
    bond_numbers : list
        Bonds to consider when splitting molecules.
    bond_cutoffs : list
        Cutoff distance for bond calculation.

    """
    scan_df = pd.DataFrame()

    scaling_factors = np.linspace(*scaling_range, n_data)

    symbols = atoms.symbols
    positions = atoms.positions
    cell = np.diagonal(atoms.cell)
    cell_full = atoms.cell
    cell_bond = np.concatenate([cell, np.array([90, 90, 90])])

    #Find all bonds between atoms
    for i in range(len(bond_numbers)):
        bond_number = bond_numbers[i]
        bonds_c, _ = make_bonds(bond_number[0], bond_number[1], atoms.positions, atoms.numbers, cell_bond , cutoff=bond_cutoffs[i])
        if i == 0:
            bonds = bonds_c
        else: 
            bonds = np.concatenate([bonds, bonds_c])

    #Assume complete molecules
    reconstructed_positions = make_molecules_whole(positions, bonds, cell[:3])

    masses = numbers_to_mass(atoms.numbers)
    
    #Split snapshot to individual molecules, assuming similar molecules here
    n_mols, split_idx = find_molecules(bonds)
    #split_idx = np.linspace(0, len(masses), n_mols+1, dtype=int)
    mol_masses = split_to_mols(masses, split_idx)
    mol_positions = split_to_mols(reconstructed_positions, split_idx)
    mol_numbers = split_to_mols(atoms.numbers, split_idx)

    #Create new atoms objects with scaled volume
    for i, f in enumerate(scaling_factors):
        positions, box = scale_simulation_box(mol_positions, cell, scaling_factor = f, mol_masses = mol_masses)
        positions_conc = np.concatenate(positions)
        scaled_atoms = deepcopy(atoms)
        scaled_atoms.positions = positions_conc
        scaled_atoms.cell = cell_full*f

        #save also individual molecules
        if return_individual_mols:
            individual_list = []
            for i in range(n_mols):
                if not isinstance(cell_size_individual, list) and not isinstance(cell_size_individual, np.ndarray):
                    indi_atoms = Atoms(numbers=mol_numbers[i], positions=mol_positions[i], pbc=True, cell=cell_full)
                else:
                    indi_atoms = Atoms(numbers=mol_numbers[i], positions=mol_positions[i], pbc=True, cell=cell_size_individual)
                individual_list.append(indi_atoms)
                df = pd.DataFrame({'ase_atoms': [scaled_atoms], 'individual_mols': [individual_list]}, index=[i])
        else:
            df = pd.DataFrame({'ase_atoms': [scaled_atoms]}, index=[i])
            
        scan_df = pd.concat([scan_df, df])

    return scan_df

def get_smiles_from_ase(atoms, bond_numbers = [[1,6], [6,6]], bond_cutoffs=[1.8, 1.8]):
    """Get SMILES from ASE atoms. Only works for linear molecules"""
    symbols = atoms.symbols
    positions = atoms.positions
    cell = np.diagonal(atoms.cell)
    cell_full = atoms.cell
    cell_bond = np.concatenate([cell, np.array([90, 90, 90])])

    #Find all bonds between atoms
    for i in range(len(bond_numbers)):
        bond_number = bond_numbers[i]
        bonds_c, _ = make_bonds(bond_number[0], bond_number[1], atoms.positions, atoms.numbers, cell_bond , cutoff=bond_cutoffs[i])
        if i == 0:
            bonds = bonds_c
        else:
            bonds = np.concatenate([bonds, bonds_c])

    #Assume complete molecules
    reconstructed_positions = make_molecules_whole(positions, bonds, cell[:3])

    masses = numbers_to_mass(atoms.numbers)
    
    #Split snapshot to individual molecules, assuming similar molecules here
    n_mols, split_idx = find_molecules(bonds)
    #split_idx = np.linspace(0, len(masses), n_mols+1, dtype=int)
    mol_masses = split_to_mols(masses, split_idx)
    mol_positions = split_to_mols(reconstructed_positions, split_idx)
    mol_numbers = split_to_mols(atoms.numbers, split_idx)
    
    smiles = ""
    for n in mol_numbers[0]:
        if n==6:
            smiles = smiles+"C"
        elif n==8:
            smiles = smiles+"O"

    return smiles
    