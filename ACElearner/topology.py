"""
Determine the molecular topology.
"""
import os
import numpy as np

from ACElearner.read_force_field import get_atom_type_dict, get_bond_type_dict, get_angle_type_dict, get_dihedral_type_dict

from ACElearner.assign_atoms import assign_atom_types
from ACElearner.generate_polymer import generate_pe_chain
from ACElearner.topology_utils import numpy_to_rdkit, smiles_to_mol

def get_bonds(atom_types, bonds, atom_type_dict, bond_type_dict):
    #Set bond types
    for i in range(len(bonds)):
        bond = bonds[i]
        t1 = atom_type_dict[atom_types[bond[0]]]['bond']
        t2 = atom_type_dict[atom_types[bond[1]]]['bond']


        keys = list(bond_type_dict['params'].keys())

        bond_id = None
        if t1 in keys:
            if t2 in list(bond_type_dict['params'][t1].keys()):
                bond_id = bond_type_dict['params'][t1][t2]['id']
        if bond_id == None:
            if t2 in keys:
                if t2 in list(bond_type_dict['params'][t2].keys()):
                    bond_id = bond_type_dict['params'][t2][t1]['id']
                else:
                    raise Exception('Bond Type not implemented: {} {}'.format(t1, t2))
            else:
                raise Exception('Bond Type not implemented: {} {}'.format(t1, t2))

        bonds[i][2] = bond_id

    return bonds

def generate_molecule_topology(smiles, 
                               topology_type='all-atoms', 
                               ff_file=None, 
                               rules_file=None,
                               use_random_coords=False, 
                               random_state=-1, 
                               verbose=False, 
                               pe_polymer_generator=False):
    
    # Generate the molecule
    if pe_polymer_generator:
        N = smiles.count('C')
        other_chars = set(smiles) - {'C'}
        if other_chars:
            raise Exception("Polyethylene chain not possible. Other atoms than carbon found:", other_chars)

        if topology_type=='all-atoms':
            coords, atom_types, bonds = generate_pe_chain(N, max_tries=100, add_hydrogen=True)
        elif topology_type=='united-atoms':
            coords, atom_types, bonds = generate_pe_chain(N, max_tries=100, add_hydrogen=False)
            
        # Convert to RDKit Mol
        mol = numpy_to_rdkit(coords, atom_types, bonds)
        info = get_mol_topology(mol, topology_type, ff_file, rules_file, verbose=False)
    
    else:
        if topology_type=='all-atoms':
            mol = smiles_to_mol(smiles, add_hydrogen=True, use_random_coords=use_random_coords, random_state=random_state)
        elif topology_type=='united-atoms':
            mol = smiles_to_mol(smiles, add_hydrogen=False, use_random_coords=use_random_coords, random_state=random_state)
        #Get topology
        info = get_mol_topology(mol, topology_type, ff_file, rules_file, verbose=False)

    return info
    

def get_mol_topology(mol, topology_type, ff_file, rules_file=None, verbose=False):
    #Create mol from smiles
    if isinstance(mol, str):
        if topology_type=='all-atoms':
            mol = smiles_to_mol(mol, add_hydrogen=True, use_random_coords=True)
        elif topology_type == 'united-atoms':
            mol = smiles_to_mol(mol, add_hydrogen=False, use_random_coords=True)
    
    atom_type_dict = get_atom_type_dict(ff_file, topology_type)
    bond_type_dict = get_bond_type_dict(ff_file, topology_type)
    angle_type_dict = get_angle_type_dict(ff_file, topology_type)
    dihedral_type_dict = get_dihedral_type_dict(ff_file, topology_type)
    
    # Get atom symbols
    symbols = {}
    charges_list = []
    atom_type_list = []
    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol()
        symbols[atom.GetIdx()] = symbol 
    
    # Get Neighbour and bond information

    neighbours = {}
    for atom in mol.GetAtoms():
        neighbours[atom.GetIdx()] = []


    bonds = []
    for bond in mol.GetBonds():
        atom1, atom2 = bond.GetBeginAtom(), bond.GetEndAtom()
        bonds.append([atom1.GetIdx(), atom2.GetIdx(), bond.GetBondType()])
        l1 = neighbours[atom1.GetIdx()]
        l2 = neighbours[atom2.GetIdx()]

        l1.append(atom2.GetIdx())
        l2.append(atom1.GetIdx())

        neighbours[atom1.GetIdx()] = l1
        neighbours[atom2.GetIdx()] = l2
        
    if rules_file == None:
        #Get path of default rules file
        if topology_type == 'all-atoms':
            package_dir = os.path.dirname(os.path.abspath(__file__))
            rules_file = os.path.join(package_dir, 'templates', 'type_rules_all_atoms.yaml')
        elif topology_type == 'united-atoms':
            package_dir = os.path.dirname(os.path.abspath(__file__))
            rules_file = os.path.join(package_dir, 'templates', 'type_rules_united_atoms.yaml')
            
    atom_types = assign_atom_types(mol, neighbours, rules_file)
    bonds = get_bonds(atom_types, bonds, atom_type_dict, bond_type_dict)

    atom_type_unique = np.unique(np.array(list(atom_types.values())))
    atom_type_to_number = {}
    atom_number_to_element = {}

    for i, a in enumerate(atom_type_unique):
        atom_type_to_number[a] = i
        atom_number_to_element[i] = atom_type_dict[a]['element']

    
    bond_type_unique = np.unique(np.array(bonds)[:,2])
    bond_type_to_number = {}
    for i, b in enumerate(bond_type_unique):
        bond_type_to_number[b] = i

    #Calculate angles

    angles = []
    for i in range(len(bonds)):
        bond = bonds[i]
        idx1 = bond[0]
        idx2 = bond[1]

        for idx3 in neighbours[idx1]:
            if idx3 != idx2:
                if [idx3, idx1, idx2, 0] not in angles:
                    angles.append([idx2, idx1, idx3, 0])
                
        for idx3 in neighbours[idx2]:
            if idx3 != idx1:
                if [idx3, idx2, idx1, 0] not in angles: 
                    angles.append([idx1, idx2, idx3, 0])

    # Calculate dihedrals
    dihedrals = []
    for i in range(len(angles)):
        angle = angles[i]
        idx1 = angle[0]
        idx2 = angle[1]
        idx3 = angle[2]

        for idx4 in neighbours[idx1]:
            if idx4 != idx2:
                if [idx3, idx2, idx1, idx4, 0] not in dihedrals:
                    dihedrals.append([idx4, idx1, idx2, idx3, 0])
                
        for idx4 in neighbours[idx3]:
            if idx4 != idx2:
                if [idx1, idx2, idx3, idx4, 0] not in dihedrals: 
                    dihedrals.append([idx4, idx3, idx2, idx1, 0])

    #Get angle types
    for i in range(len(angles)):
        angle = angles[i]
        idx1 = angle[0]
        idx2 = angle[1]
        idx3 = angle[2]
        t1 = atom_type_dict[atom_types[idx1]]['bond']
        t2 = atom_type_dict[atom_types[idx2]]['bond']
        t3 = atom_type_dict[atom_types[idx3]]['bond']

        keys = list(angle_type_dict['params'].keys())

        assigned = False
        if t1 in keys:
            if t2 in list(angle_type_dict['params'][t1].keys()):
                if t3 in list(angle_type_dict['params'][t1][t2].keys()):
                    angle_id = angle_type_dict['params'][t1][t2][t3]['id']
                    assigned = True
        if t3 in keys:
            if t2 in list(angle_type_dict['params'][t3].keys()):
                if t1 in list(angle_type_dict['params'][t3][t2].keys()):
                    angle_id = angle_type_dict['params'][t3][t2][t1]['id']
                    assigned = True

        if assigned == True:
            angles[i][3] = angle_id
        else:
            #print(idx1, idx2, idx3)
            raise Exception('Angle Type not implemented: {} {} {}'.format(t1, t2, t3))
    
    angle_type_unique = np.unique(np.array(angles)[:,3])
    angle_type_to_number = {}
    for i, b in enumerate(angle_type_unique):
        angle_type_to_number[b] = i

    #Get dihedral types
    for i in range(len(dihedrals)):
        dihedral = dihedrals[i]
        idx1 = dihedral[0]
        idx2 = dihedral[1]
        idx3 = dihedral[2]
        idx4 = dihedral[3]
        t1 = atom_type_dict[atom_types[idx1]]['bond']
        t2 = atom_type_dict[atom_types[idx2]]['bond']
        t3 = atom_type_dict[atom_types[idx3]]['bond']
        t4 = atom_type_dict[atom_types[idx4]]['bond']

        keys = list(dihedral_type_dict['params'].keys())

        assigned = False
        if t1 in keys:
            if t2 in list(dihedral_type_dict['params'][t1].keys()):
                if t3 in list(dihedral_type_dict['params'][t1][t2].keys()):
                    if t4 in list(dihedral_type_dict['params'][t1][t2][t3].keys()):
                        dihedral_id = dihedral_type_dict['params'][t1][t2][t3][t4]['id']
                        assigned = True
        if t4 in keys:
            if t3 in list(dihedral_type_dict['params'][t4].keys()):
                if t2 in list(dihedral_type_dict['params'][t4][t3].keys()):
                    if t1 in list(dihedral_type_dict['params'][t4][t3][t2].keys()):
                        dihedral_id = dihedral_type_dict['params'][t4][t3][t2][t1]['id']
                        assigned = True

        if assigned == True:
            dihedrals[i][4] = dihedral_id
        else:
            #print(idx1, idx2, idx3)
            raise Exception('Dihedral Type not implemented: {} {} {} {}'.format(t1, t2, t3, t4))

    dihedral_type_unique = np.unique(np.array(dihedrals)[:,4])
    dihedral_type_to_number = {}
    for i, b in enumerate(dihedral_type_unique):
        dihedral_type_to_number[b] = i

    coords = mol.GetConformers()[0].GetPositions()

    pair_coeff_dict = {}
    bond_coeff_dict = {}
    angle_coeff_dict = {}
    dihedral_coeff_dict = {}
        
    for i, coord in enumerate(coords):
        x, y, z = coord

    for i, atom_type_sym in enumerate(coords):
        atom_type_sym = atom_types[int(i)]
        atom_type = int(atom_type_to_number[atom_type_sym])+1
        atom_type_list.append(atom_type)
        
    for i, atom_type_sym in enumerate(coords):
        atom_type_sym = atom_types[int(i)]
        charge = atom_type_dict[atom_type_sym]['charge']
        charges_list.append(charge)
    
    # Bonds
    for i, bond in enumerate(bonds):
        atom1, atom2, bond_type = bond
        bond_type_u = int(bond_type_to_number[bond_type])+1

    #Angles
    for i, angle in enumerate(angles):
        atom1, atom2, atom3, angle_type = angle
        angle_type_u = int(angle_type_to_number[angle_type])+1

    #Dihedrals
    for i, dihedral in enumerate(dihedrals):
        atom1, atom2, atom3, atom4, dihedral_type = dihedral
        dihedral_type_u = int(dihedral_type_to_number[dihedral_type])+1

    info = {}
    info['mol'] = mol
    info['coords'] = coords
    info['types'] = atom_type_list
    info['atom_types'] = atom_types
    info['bonds'] = bonds
    info['angles'] = angles
    info['dihedrals'] = dihedrals
    info['charges'] = charges_list
    info['atom_type_unique'] = atom_type_unique
    info['bond_type_unique'] = bond_type_unique
    info['angle_type_unique'] = angle_type_unique
    info['dihedral_type_unique'] = dihedral_type_unique
    info['pair_coeff'] = pair_coeff_dict
    info['bond_coeff'] = bond_coeff_dict
    info['angle_coeff'] = angle_coeff_dict
    info['dihedral_coeff'] = dihedral_coeff_dict
    info['bond_style'] = bond_type_dict['style']
    info['angle_style'] = angle_type_dict['style']
    info['dihedral_style'] = dihedral_type_dict['style']

    info['bond_type_to_number'] = bond_type_to_number
    info['angle_type_to_number'] = angle_type_to_number
    info['dihedral_type_to_number'] = dihedral_type_to_number

    info['atom_type_dict'] = atom_type_dict
    info['bond_type_dict'] = bond_type_dict
    info['angle_type_dict'] = angle_type_dict
    info['dihedral_type_dict'] = dihedral_type_dict

    info['atom_type_to_number'] = atom_type_to_number
    info['atom_type_to_element'] = atom_number_to_element

    total_charge = np.round(np.sum(np.array(charges_list)), 6)

    if verbose:
        print('Total charge: {}'.format(total_charge))
    if total_charge != 0:
        print('Total charge is NOT zero. Check parameters carefully.')
    
    return info