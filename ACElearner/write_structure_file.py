"""
Functionality to write different structure files, including Lammps mol files, Lammps structure files and
utilities to write parts of the mol topology.
"""

from ACElearner.read_force_field import extract_bond_types, extract_angle_types, extract_dihedral_types

def write_mol_file(info, 
                   outfile='mol.txt', 
                   verbose=False):

    mol = info['mol']
    coords = info['coords']
    atom_type_list = info['types']
    atom_types = info['atom_types']
    bonds = info['bonds']
    angles = info['angles']
    dihedrals = info['dihedrals']
    charges_list = info['charges']
    atom_type_unique = info['atom_type_unique']
    bond_type_unique = info['bond_type_unique']
    angle_type_unique = info['angle_type_unique']
    dihedral_type_unique = info['dihedral_type_unique']
    pair_coeff_dict = info['pair_coeff']
    bond_coeff_dict = info['bond_coeff'] 
    angle_coeff_dict = info['angle_coeff']
    dihedral_coeff_dict = info['dihedral_coeff'] 

    bond_type_to_number = info['bond_type_to_number']  
    angle_type_to_number = info['angle_type_to_number']
    dihedral_type_to_number = info['dihedral_type_to_number']
    
    atom_type_dict = info['atom_type_dict'] 
    bond_type_dict = info['bond_type_dict'] 
    angle_type_dict = info['angle_type_dict']
    dihedral_type_dict = info['dihedral_type_dict']
    
    # Write LAMMPS input file
    with open(outfile, 'w') as f:
        # Header
        f.write('# LAMMPS input file\n\n')
        
        # Atom types
        f.write(f'{mol.GetNumAtoms()} atoms \n')
        f.write(f'{len(bonds)} bonds \n')
        f.write(f'{len(angles)} angles \n')
        f.write(f'{len(dihedrals)} dihedrals \n')

        f.write('\nCoords \n\n')
        for i, coord in enumerate(coords):
            x, y, z = coord
            f.write(f'{i+1:.0f} {x:.4f} {y:.4f} {z:.4f}\n')

        f.write('\nTypes \n\n')
        for i, atom_type in enumerate(atom_type_list):
            f.write(f'{i+1:.0f} {atom_type: .0f}\n')
            
        f.write('\nCharges\n\n')
        for i, charge in enumerate(charges_list):
            f.write(f'{i+1:.0f} {charge: .3f}\n')
        
        # Bonds
        f.write('\n\nBonds\n\n')
        for i, bond in enumerate(bonds):
            atom1, atom2, bond_type = bond
            bond_type_u = int(bond_type_to_number[bond_type])+1
            f.write(f'{i+1:.0f} {bond_type_u} {atom1+1} {atom2+1}\n')

        f.write('\n\nAngles\n\n')
        for i, angle in enumerate(angles):
            atom1, atom2, atom3, angle_type = angle
            angle_type_u = int(angle_type_to_number[angle_type])+1
            
            f.write(f'{i+1: .0f} {angle_type_u} {atom1+1} {atom2+1} {atom3+1}\n')

        f.write('\n\nDihedrals\n\n')
        for i, dihedral in enumerate(dihedrals):
            atom1, atom2, atom3, atom4, dihedral_type = dihedral
            dihedral_type_u = int(dihedral_type_to_number[dihedral_type])+1
            
            f.write(f'{i+1: .0f} {dihedral_type_u} {atom1+1} {atom2+1} {atom3+1} {atom4+1}\n')
    if verbose:
        print("LAMMPS input file generated: {}".format(outfile))

    return info

def write_restart_atoms(info, coords, outfile='mol.txt'):
    # Atoms

    mol = info['mol']
    charges_list = info['charges'] 
    atom_type_unique = info['atom_type_unique']
    pair_coeff_dict = info['pair_coeff'] 
    bond_coeff_dict = info['bond_coeff'] 
    angle_coeff_dict = info['angle_coeff']
    dihedral_coeff_dict = info['dihedral_coeff']
    bond_type_unique = info['bond_type_unique']
    angle_type_unique = info['angle_type_unique'] 
    dihedral_type_unique = info['dihedral_type_unique'] 
    atom_type_dict = info['atom_type_dict'] 

    
    with open(outfile, 'a') as f:
        f.write('\nAtoms #full \n')
        f.write('#id mol type charge x y z\n')
        for i, coord in enumerate(coords):
            x, y, z = coord
            atom_type_sym = atom_types[int(i)]
            atom_type = int(atom_type_to_number[atom_type_sym])+1
            charge = atom_type_dict[atom_type_sym]['charge']
            charges_list.append(charge)
            f.write(f'{i+1:.0f} 1 {atom_type: .0f} {charge: .3f} {x:.4f} {y:.4f} {z:.4f} 0 0 0 \n')

def write_masses(info, outfile='mol.txt'):
    mol = info['mol']
    charges_list = info['charges'] 
    atom_type_unique = info['atom_type_unique']
    pair_coeff_dict = info['pair_coeff'] 
    bond_coeff_dict = info['bond_coeff'] 
    angle_coeff_dict = info['angle_coeff']
    dihedral_coeff_dict = info['dihedral_coeff']
    bond_type_unique = info['bond_type_unique']
    angle_type_unique = info['angle_type_unique'] 
    dihedral_type_unique = info['dihedral_type_unique'] 

    atom_type_dict = info['atom_type_dict'] 
    bond_type_dict = info['bond_type_dict'] 
    angle_type_dict = info['angle_type_dict']
    dihedral_type_dict = info['dihedral_type_dict']
    
    with open(outfile, 'a') as f:
        f.write('\n#Masses \n\n')
        for i, atom_type in enumerate(atom_type_unique):
            m = atom_type_dict[atom_type]['mass']
            f.write(f'mass {i+1: .0f} {m: .3f} #{atom_type}\n')

def write_coeffs(info, outfile='mol.txt'):
    
    mol = info['mol']
    charges_list = info['charges'] 
    atom_type_unique = info['atom_type_unique']
    pair_coeff_dict = info['pair_coeff'] 
    bond_coeff_dict = info['bond_coeff'] 
    angle_coeff_dict = info['angle_coeff']
    dihedral_coeff_dict = info['dihedral_coeff']
    bond_type_unique = info['bond_type_unique']
    angle_type_unique = info['angle_type_unique'] 
    dihedral_type_unique = info['dihedral_type_unique'] 
    dihedral_style = info['dihedral_style']

    atom_type_dict = info['atom_type_dict'] 
    bond_type_dict = info['bond_type_dict'] 
    angle_type_dict = info['angle_type_dict']
    dihedral_type_dict = info['dihedral_type_dict']
    
    with open(outfile, 'a') as f:
        f.write('\n#Masses \n\n')
        for i, atom_type in enumerate(atom_type_unique):
            m = atom_type_dict[atom_type]['mass']
            f.write(f'mass {i+1: .0f} {m: .3f} #{atom_type}\n')

        f.write('\n#Pair Coeffs\n\n')
        for i, atom_type in enumerate(atom_type_unique):
            eps = atom_type_dict[atom_type]['epsilon']
            sig = atom_type_dict[atom_type]['sigma']
            f.write(f'pair_coeff {i+1: .0f} {i+1: .0f} {eps: .5f} {sig: .5f} #{atom_type}\n')
            pair_coeff_dict[str(i)] = {'epsilon': eps, 'sigma': sig, 'atom_type': atom_type}

        f.write('\n#Bond Coeffs\n\n')
        mapped_bond_dict = extract_bond_types(bond_type_dict)
        for i, bond_type in enumerate(bond_type_unique):
            d = mapped_bond_dict[bond_type]['d']
            k = mapped_bond_dict[bond_type]['k']
            f.write(f'bond_coeff {i+1: .0f} {k: .3f} {d: .3f} #{bond_type}\n')
            bond_coeff_dict[str(i)] = {'k': k, 'd': d, 'bond_type': bond_type}

        f.write('\n#Angle Coeffs\n\n')
        mapped_angle_dict = extract_angle_types(angle_type_dict)
        for i, angle_type in enumerate(angle_type_unique):
            a = mapped_angle_dict[angle_type]['a']
            k = mapped_angle_dict[angle_type]['k']
            f.write(f'angle_coeff {i+1: .0f} {k: .3f} {a: .3f} #{angle_type}\n')
            angle_coeff_dict[str(i)] = {'k': k, 'a': a, 'angle_type': angle_type}

        if dihedral_style == 'fourier':
            f.write('\n#Dihedral Coeffs\n\n')
            mapped_dihedral_dict = extract_dihedral_types(dihedral_type_dict)
            for i, dihedral_type in enumerate(dihedral_type_unique):
                c1 = mapped_dihedral_dict[dihedral_type]['c1']
                c2 = mapped_dihedral_dict[dihedral_type]['c2']
                c3 = mapped_dihedral_dict[dihedral_type]['c3']
                c4 = mapped_dihedral_dict[dihedral_type]['c4']
                f.write(f'dihedral_coeff {i+1: .0f} 4 {c1: .5f} 1 0.0 {c2: .5f} 2 180.0  {c3: .5f} 3 0.0 {c4: .5f} 4 180.0 #{dihedral_type}\n')
                dihedral_coeff_dict[str(i)] = {'c1': c1, 'c2': c2, 'c3': c3, 'c4': c4, 'dihedral_type': dihedral_type}
        elif dihedral_style == 'nharmonic':
            f.write('\n#Dihedral Coeffs\n\n')
            mapped_dihedral_dict = extract_dihedral_types(dihedral_type_dict)
            for i, dihedral_type in enumerate(dihedral_type_unique):
                keys = mapped_dihedral_dict[dihedral_type].keys()
                lkeys = len(keys)
                ddict = {'dihedral_type': dihedral_type}
                string = f'dihedral_coeff {i+1: .0f} {lkeys: .0f}'
                for idx in range(lkeys):
                    idx_c = 'c{}'.format(idx)
                    cn = mapped_dihedral_dict[dihedral_type][idx_c]
                    string = string + f' {cn: .5f}'
                    ddict[idx_c] = cn
                string = string + f' #{dihedral_type}\n' 
                f.write(string)
                dihedral_coeff_dict[str(i)] = ddict


def write_lmp_structure(outfile, ase_atoms, info):

    mol = info['mol']
    charges_list = info['charges'] 
    atom_type_unique = info['atom_type_unique']
    pair_coeff_dict = info['pair_coeff'] 
    bond_coeff_dict = info['bond_coeff'] 
    angle_coeff_dict = info['angle_coeff']
    dihedral_coeff_dict = info['dihedral_coeff']
    bond_type_unique = info['bond_type_unique']
    angle_type_unique = info['angle_type_unique'] 
    dihedral_type_unique = info['dihedral_type_unique'] 

    bond_type_to_number = info['bond_type_to_number']
    angle_type_to_number = info['angle_type_to_number'] 
    dihedral_type_to_number = info['dihedral_type_to_number']

    types = info['types']
    bonds = info['bonds'] 
    angles = info['angles'] 
    dihedrals = info['dihedrals'] 
    charges = info['charges'] 

    particles_per_mol = len(charges)
    coords = ase_atoms.positions
    cell = ase_atoms.cell

    n_particles = len(coords)
    n_mols = int(n_particles/particles_per_mol)
    n_bonds = n_mols*len(bonds)
    n_angles = n_mols*len(angles)
    n_dihedrals = n_mols*len(dihedrals)
    
    n_atom_types = len(atom_type_unique)
    n_bond_types = len(bond_type_unique)
    n_angle_types = len(angle_type_unique)
    n_dihedral_types = len(dihedral_type_unique)

    with open(outfile, 'w') as f: 
        f.write("""# header section:
{} atoms
{} bonds
{} angles
{} dihedrals

{} atom types
{} bond types
4 extra bond per atom 
{} angle types
10 extra angle per atom 
{} dihedral types
20 extra angle per atom 
20 extra special per atom 

-0.0 {} xlo xhi      
-0.0 {} ylo yhi        
-0.0 {} zlo zhi 

# body section:
""".format(n_particles, n_bonds, n_angles, n_dihedrals, 
           n_atom_types, n_bond_types, n_angle_types, n_dihedral_types, 
           cell[0][0], cell[1][1], cell[2][2]))
    
    with open(outfile, 'a') as f:
        f.write('Atoms \n\n')
        for i, coord in enumerate(coords):
            mol_p = i%particles_per_mol
            n_mol = int(i/particles_per_mol)+1
            a_type = types[mol_p]
            c = charges[mol_p]
            x, y, z = coord
            f.write(f'{i+1:.0f} {n_mol:.0f} {a_type:.0f} {c:.4f} {x:.8f} {y:.8f} {z:.8f}\n')

        f.write('\n\nBonds\n\n')
        counter = 1
        for n in range(n_mols):
            mod = n*particles_per_mol
            for i, bond in enumerate(bonds):
                atom1, atom2, bond_type = bond
                bond_type_u = int(bond_type_to_number[bond_type])+1
                f.write(f'{counter:.0f} {bond_type_u} {atom1+1+mod} {atom2+1+mod}\n')
                counter +=1

        
        f.write('\n\nAngles\n\n')
        counter = 1
        for n in range(n_mols):
            mod = n*particles_per_mol
            for i, angle in enumerate(angles):
                atom1, atom2, atom3, angle_type = angle
                angle_type_u = int(angle_type_to_number[angle_type])+1
                f.write(f'{counter: .0f} {angle_type_u} {atom1+1+mod} {atom2+1+mod} {atom3+1+mod}\n')
                counter +=1


        f.write('\n\nDihedrals\n\n')
        counter = 1
        for n in range(n_mols):
            mod = n*particles_per_mol
            for i, dihedral in enumerate(dihedrals):
                atom1, atom2, atom3, atom4, dihedral_type = dihedral
                dihedral_type_u = int(dihedral_type_to_number[dihedral_type])+1
                f.write(f'{counter: .0f} {dihedral_type_u} {atom1+1+mod} {atom2+1+mod} {atom3+1+mod} {atom4+1+mod}\n')
                counter +=1

