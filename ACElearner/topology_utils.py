import numpy as np
from collections import Counter, defaultdict

from rdkit import Chem
from rdkit.Chem import AllChem

def numpy_to_rdkit(coords, atom_types, bonds):
    """
    Convert all-atom NumPy chain to RDKit Mol with 3D coordinates.
    
    Parameters
    ----------
    coords : (N,3) ndarray
        Cartesian coordinates of all atoms
    atom_types : list of str
        Atom types, e.g. 'C' or 'H'
    bonds : list of tuples
        Bond connectivity (i,j)
    
    Returns
    -------
    mol : RDKit Mol
        Fully connected molecule with 3D coordinates
    """
    N = len(atom_types)
    mol = Chem.RWMol()
    
    # Add atoms
    for at in atom_types:
        mol.AddAtom(Chem.Atom(at))
    
    # Add bonds
    for i,j in bonds:
        mol.AddBond(i,j,Chem.BondType.SINGLE)
    
    mol = mol.GetMol()
    
    # Add conformer with positions
    conf = Chem.Conformer(N)
    for i, pos in enumerate(coords):
        conf.SetAtomPosition(i, tuple(pos))
    
    mol.AddConformer(conf)
    
    return mol

def smiles_to_mol(smiles, add_hydrogen=True, use_random_coords=False, random_state=-1):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Failed to parse SMILES: {smiles}")
    AllChem.Compute2DCoords(mol)

    if add_hydrogen:
        mol = Chem.AddHs(mol)
    # Get coordinates
    if len(smiles)>40 or use_random_coords==True:
        AllChem.EmbedMolecule(mol, useRandomCoords=True, randomSeed=random_state)
    else:
        AllChem.EmbedMolecule(mol, randomSeed=random_state)
    AllChem.MMFFOptimizeMolecule(mol)
    return mol

def get_neigh_dict(atom, neighbours, mol):
    """Get neighbour indices and neighbour atoms types of a central atom

    Parameters:
    -----------
    atom : rdkit atom
        Central atom
    neighbours : list
        List of neighbours of all atoms. The neighbours are given as indices.
    mol : rdkit mol
        RDKit molecule object containing all atoms

    Returns:
    --------
    e_dict : dict
        Dictionary which counts number of neighbouring atom types in format
        {'H': 2, 'C': 2, 'O': 0}.
    idx_dict : dict
        Dictionary which contains indices of neighbouring atoms by atom type in format
        {'H': [idx1, idx2], 'C': [idx3, idx4], 'O': []}.

    """
    idx = int(atom.GetIdx())
    neigh = neighbours[idx]
    neigh_type = [mol.GetAtoms()[k].GetSymbol() for k in neigh]

    #Set of known elements
    #Add more if needed
    ORGANIC_ELEMENTS = [
        "H", "C", "N", "O", "S", "P",          
        "F", "Cl", "Br", "I", "other"                
    ]
    
    # Counter – how many neighbours of each element
    e_counter = Counter()                     # e_counter['C'] → 3, etc.
    # defaultdict(list) – list of neighbour indices for each element
    idx_dict   = defaultdict(list)            # idx_dict['O'] → [12, 45, …]
    
    #Account for unkown elements
    OTHER = "other"
    
    #Loop over all neighbours
    for n, t in zip(neigh, neigh_type):
    
        t = t.capitalize() if len(t) > 1 else t.upper()
        bucket = t if t in ORGANIC_ELEMENTS else OTHER
    
        e_counter[bucket] += 1          # count it
        idx_dict[bucket].append(n)      # store the neighbour index

    #Convert to plain dict
    e_dict = {el: e_counter.get(el, 0) for el in ORGANIC_ELEMENTS}
    idx_dict = {el: idx_dict.get(el, []) for el in ORGANIC_ELEMENTS}
    
    # raise exception if unknown elements are found
    if OTHER in e_counter:
        raise Exception(f"Found {e_counter[OTHER]} neighbours of unknown element(s): "
              f"{idx_dict[OTHER]}")

    return e_dict, idx_dict