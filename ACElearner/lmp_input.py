import ase
from ase import Atoms
from pyace import PyACECalculator
from tqdm import tqdm
from ase.visualize import view
from ase.visualize.ngl import view_ngl

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from ase.calculators.lj import LennardJones

import matplotlib.pyplot as plt
import numpy as np

import os
from copy import deepcopy
import shutil

import MDAnalysis as mda
from MDAnalysis.analysis import align
import MDAnalysis.transformations as trans
import pandas as pd
import numpy as np
from copy import deepcopy

from ACElearner import utils
from ACElearner import sim
from ACElearner import pace
from ACElearner.write_structure_file import write_coeffs, write_masses

import warnings
warnings.filterwarnings('ignore')

def write_input(file, sim_dict, info_dict):
    key_val = {'box_length': 6.1,
               'n_mols': 2,
               'particles_per_mol':3,
               'freq_outputs': 1000,
               'n_runs': 1000000,
               'v_temp':1,
               'timestep': 0.001,
               'cutoff':10.0,
               'cutoff_coul':10.0,
               'mol_path':'mol.txt',
               'seed': 42,
               'smiles': 'CCCC',
               'overlap': 2.5,
               'dispersion_corr' : True,
               'charge_interactions' : 'long-range',
               'force_field' : 'all-atoms'
        
    }

    n_atom_types = len(info_dict['atom_type_unique'])
    n_bond_types = len(info_dict['bond_type_unique'])
    n_angle_types = len(info_dict['angle_type_unique'])
    n_dihedral_types = len(info_dict['dihedral_type_unique'])
    
    if sim_dict == None:
        sim_dict = {}
        
    for k in key_val.keys():
        if k not in sim_dict.keys():
            sim_dict[k] = key_val[k]

    dispersion_corr = sim_dict['dispersion_corr']
    charge_interactions = sim_dict['charge_interactions']
    force_field = sim_dict['force_field']

    # auch wenn eine Datei schon vorhanden ist wird diese überschrieben
    with open(file, 'w') as outfile: 
    # alles was hier steht kommt in das input file 
        outfile.write("""
# LAMMPS input script
# Define the number of atoms
variable n equal """+str(sim_dict['n_mols'])+"""

# Set the simulation box size
variable L equal """+str(sim_dict['box_length'])+"""

# Set the output frequency
variable o equal """+str(sim_dict['freq_outputs'])+"""

# Set the unit style
units metal

atom_style full

# Create a simulation box
region box block 0 $L 0 $L 0 $L
create_box {} box bond/types {} extra/bond/per/atom 4 angle/types {} extra/angle/per/atom 10 dihedral/types {} extra/dihedral/per/atom 12 extra/special/per/atom 20
# Place atoms in the simulation box
""".format(n_atom_types, n_bond_types, n_angle_types, n_dihedral_types))

        if dispersion_corr:
            outfile.write("""

pair_style lj/long/coul/long long long {} 
pair_modify mix geometric tail no shift no
kspace_style pppm/disp 1.0e-5
kspace_modify force/disp/real 1.0e-5
kspace_modify force/disp/kspace 1.0e-5
""".format(sim_dict['cutoff']))

        else:
            if charge_interactions == 'long-range':
                outfile.write("""
    
pair_style lj/cut/coul/long {} {}
pair_modify mix geometric tail no shift yes
kspace_style pppm 1.0e-4
    """.format(sim_dict['cutoff'], sim_dict['cutoff_coul']))
            elif charge_interactions == 'cutoff':
                outfile.write("""
    
pair_style lj/cut/coul/cut {} {}
pair_modify mix geometric tail no shift yes
kspace_style pppm 1.0e-4
    """.format(sim_dict['cutoff'], sim_dict['cutoff_coul']))
                
            elif charge_interactions == 'no':
                outfile.write("""
    
pair_style lj/cut {}
pair_modify mix geometric tail no shift yes
    """.format(sim_dict['cutoff']))
            else:
                raise Exception('Charge interaction scheme not implemented')

        outfile.write("""
bond_style {}
angle_style {}
dihedral_style {}
""".format(info_dict['bond_style'], info_dict['angle_style'], info_dict['dihedral_style'])) 
    write_coeffs(info_dict, file)
    with open(file, 'a') as outfile:
        outfile.write("""
molecule mol """+str(sim_dict['mol_path'])+"""
create_atoms 0 random $n """+str(sim_dict['seed'])+""" box mol mol """+str(sim_dict['seed'])+""" overlap """+str(sim_dict['overlap'])+"""

#################################################################################################""")
        if force_field == 'all-atoms':
            outfile.write("""
special_bonds lj 0.0 0.0 0.5""")
        elif force_field == 'united-atoms':
            outfile.write("""
special_bonds lj 0.0 0.0 0.0""")
        
        outfile.write("""
velocity all create """+str(sim_dict['v_temp'])+""" """+str(sim_dict['seed'])+"""

timestep """+str(sim_dict['timestep'])+"""

neigh_modify every 1 check yes

# Create a new fix for the second part of the simulation
fix 1 all nvt temp """+str(sim_dict['v_temp'])+""" """+str(sim_dict['v_temp'])+""" 100.0

compute atompe all pe/atom
compute pe_tot all reduce ave c_atompe
#fix pe_tot all print 1 

thermo $o
thermo_style custom step temp ke pe vol

run 1000000
reset_timestep 0

dump out all yaml 1 dump_*.yaml id type x y z fx fy fz 
dump_modify out time yes units yes thermo yes format 1 %5d every $o

dump trajectory all custom """+str(sim_dict['freq_outputs'])+""" traj.lammpstrj id type x y z fx fy fz c_atompe

#Run the simulation / Production part
run """+str(sim_dict['n_runs'])
                     )

def write_input_ace(file, sim_dict, info_dict, mapping):
    key_val = {'box_length': 6.1,
               'n_mols': 2,
               'particles_per_mol':3,
               'freq_outputs': 1000,
               'n_runs': 1000000,
               'v_temp':1,
               'equil_pressure' : 1000,
               'prod_pressure' : 1,
               'equil_mode': 'nvt',
               'prod_mode': 'nvt',
               'timestep': 0.001,
               'cutoff':10.0,
               'bond_coeff': [100, 0.5],
               'angle_coeff': [300, 107],
               'lj_coeff': [1,1],
               'mol_path':'mol.txt',
               'bond_type': 'fene',
               'mol_path':'mol.txt',
               'pot_file': 'output_potential.yaml',
               'asi_file': 'output_potential.asi',
               'freq_outputs_gamma': 10,
               'stop_gamma':25,
               'write_gamma': 5,
               'seed' : 42,
               'overlap':2.5,
               'dispersion_corr': True,
               'charge_interactions' : 'long-range',
               'force_field' : 'all-atoms'
               
    }
    
    if sim_dict == None:
        sim_dict = {}
        
    for k in key_val.keys():
        if k not in sim_dict.keys():
            sim_dict[k] = key_val[k]
    dispersion_corr = sim_dict['dispersion_corr']
    charge_interactions = sim_dict['charge_interactions']
    force_field = sim_dict['force_field']
    
    n_atom_types = len(info_dict['atom_type_unique'])
    n_bond_types = len(info_dict['bond_type_unique'])
    n_angle_types = len(info_dict['angle_type_unique'])
    n_dihedral_types = len(info_dict['dihedral_type_unique'])

    # auch wenn eine Datei schon vorhanden ist wird diese überschrieben
    with open(file, 'w') as outfile:
        # alles was hier steht kommt in das input file 
        outfile.write("""
# LAMMPS input script
# Define the number of atoms
variable n equal """+str(sim_dict['n_mols'])+"""

# Set the simulation box size
variable L equal """+str(sim_dict['box_length'])+"""

# Set the output frequency
variable o equal """+str(sim_dict['freq_outputs'])+"""

# Set the unit style
units metal

atom_style full

# Create a simulation box
region box block 0 $L 0 $L 0 $L
 create_box {} box bond/types {} extra/bond/per/atom 4 angle/types {} extra/angle/per/atom 10 dihedral/types {} extra/dihedral/per/atom 12 extra/special/per/atom 20
# Place atoms in the simulation box
""".format(n_atom_types, n_bond_types, n_angle_types, n_dihedral_types, sim_dict['cutoff'], sim_dict['cutoff']))
        
        if dispersion_corr:
            outfile.write("""

pair_style lj/long/coul/long long long {} 
pair_modify mix geometric tail no shift no
kspace_style pppm/disp 1.0e-5
kspace_modify force/disp/real 1.0e-5
kspace_modify force/disp/kspace 1.0e-5
""".format(sim_dict['cutoff']))

        else:

            if charge_interactions == 'long-range':
                outfile.write("""
    
pair_style lj/cut/coul/long {} {}
pair_modify mix geometric tail no shift yes
kspace_style pppm 1.0e-4
    """.format(sim_dict['cutoff'], sim_dict['cutoff']))
            elif charge_interactions == 'cutoff':
                outfile.write("""
    
pair_style lj/cut/coul/cut {} {}
pair_modify mix geometric tail no shift yes
kspace_style pppm 1.0e-4
    """.format(sim_dict['cutoff'], sim_dict['cutoff']))
                
            elif charge_interactions == 'no':
                outfile.write("""
    
pair_style lj/cut {}
pair_modify mix geometric tail no shift yes
    """.format(sim_dict['cutoff']))
            else:
                raise Exception('Charge interaction scheme not implemented')           

        outfile.write("""
bond_style {}
angle_style {}
dihedral_style {}
""".format(info_dict['bond_style'], info_dict['angle_style'], info_dict['dihedral_style']))
    
    write_coeffs(info_dict, file)
    
    with open(file, 'a') as outfile:
        outfile.write("""
molecule mol """+str(sim_dict['mol_path'])+"""
create_atoms 0 random $n """+str(sim_dict['seed'])+""" box mol mol """+str(sim_dict['seed'])+""" overlap """+str(sim_dict['overlap'])+""" maxtry 1000
#################################################################################################""")
        if force_field == 'all-atoms':
            outfile.write("""
special_bonds lj 0.0 0.0 0.5""")
        elif force_field == 'united-atoms':
            outfile.write("""
special_bonds lj 0.0 0.0 0.0""")
        
        outfile.write("""
velocity all create """+str(sim_dict['v_temp'])+""" """+str(sim_dict['seed'])+"""

timestep """+str(sim_dict['timestep'])+"""

neigh_modify every 1 check yes

# Create a new fix for the second part of the simulation""")

        if sim_dict['equil_mode'] == 'npt':
            outfile.write("""
fix 1 all npt temp """+str(sim_dict['v_temp'])+""" """+str(sim_dict['v_temp'])+""" 100.0 iso """+str(sim_dict['equil_pressure'])+""" """+str(sim_dict['equil_pressure'])+""" 200""")
        elif sim_dict['equil_mode'] == 'nvt':
            outfile.write("""
fix 1 all nvt temp """+str(sim_dict['v_temp'])+""" """+str(sim_dict['v_temp'])+""" 100.0""") 
        
        outfile.write("""
compute atompe all pe/atom
compute pe_tot all reduce ave c_atompe
#fix pe_tot all print 1 

thermo $o
thermo_style custom step temp ke pe vol

run 1000000
reset_timestep 0
delete_bonds all multi remove
special_bonds lj 1.0 1.0 1.0
kspace_style none

pair_style  pace/extrapolation 
pair_coeff  * * """+str(sim_dict['pot_file'])+""" """+str(sim_dict['asi_file'])+""" """+str(mapping)+"""
        """)
    
    with open(file, 'a') as outfile:
        outfile.write("""
    
################################################################################################# 

unfix 1""")
        if sim_dict['prod_mode'] == 'npt':
                outfile.write("""
fix 1 all npt temp """+str(sim_dict['v_temp'])+""" """+str(sim_dict['v_temp'])+""" 100.0 iso """+str(sim_dict['prod_pressure'])+""" """+str(sim_dict['prod_pressure'])+""" 200""")
        elif sim_dict['prod_mode'] == 'nvt':
            outfile.write("""
fix 1 all nvt temp """+str(sim_dict['v_temp'])+""" """+str(sim_dict['v_temp'])+""" 100.0""") 
    
    #dump out all yaml 1 dump_*.yaml id type x y z fx fy fz 
    #dump_modify out time yes units yes thermo yes format 1 %5d every $o

        outfile.write("""
dump trajectory all custom """+str(sim_dict['freq_outputs'])+""" traj.lammpstrj id type x y z fx fy fz c_atompe

# compute per-atom extrapolation grade every $o steps
fix pace_gamma all pair """+str(sim_dict['freq_outputs_gamma'])+""" pace/extrapolation gamma 1
# compute maximum extrapolation grade over complete structure
compute max_pace_gamma all reduce max f_pace_gamma

# dump extrapolative structures if c_max_pace_gamma > 5, skip otherwise, check every freq_outputs steps 
variable dump_skip equal "c_max_pace_gamma < """+str(sim_dict['write_gamma'])+""""
dump pace_dump all custom """+str(sim_dict['freq_outputs_gamma'])+""" extrapolative_structures.dump id type x y z f_pace_gamma
dump_modify pace_dump skip v_dump_skip

# stop simulation if maximum extrapolation grade exceeds stop_gamma
variable max_pace_gamma equal c_max_pace_gamma
fix extreme_extrapolation all halt 10 v_max_pace_gamma > """+str(sim_dict['stop_gamma'])+"""
thermo_style custom step temp ke pe vol c_max_pace_gamma

#Run the simulation / Production part
run """+str(sim_dict['n_runs'])+"""
    """)

def write_input_single_point(file, sim_dict, info_dict):
    key_val = {'box_length': 6.1,
               'n_mols': 2,
               'particles_per_mol':3,
               'freq_outputs': 1000,
               'n_runs': 1000000,
               'v_temp':1,
               'timestep': 0.001,
               'cutoff':3.0,
               'cutoff_coul': 10.0,
               'mol_path':'mol.txt',
               'bond_type': 'fene',
               'dispersion_corr' : True,
               'charge_interactions' : 'long-range',
               'force_field' : 'all-atoms'
    }
    
    if sim_dict == None:
        sim_dict = {}
        
    for k in key_val.keys():
        if k not in sim_dict.keys():
            sim_dict[k] = key_val[k]
    dispersion_corr = sim_dict['dispersion_corr']
    charge_interactions = sim_dict['charge_interactions'] 
    force_field = sim_dict['force_field']

    # auch wenn eine Datei schon vorhanden ist wird diese überschrieben
    with open(file, 'w') as outfile:
        # alles was hier steht kommt in das input file 
        outfile.write("""
# LAMMPS input script
# Define the number of atoms

# Set the simulation box size

# Set the output frequency
variable o equal """+str(sim_dict['freq_outputs'])+"""

# Set the unit style
units metal

atom_style full

# Create a simulation box
read_data data.lammps
""")

        if dispersion_corr:
            outfile.write("""

pair_style lj/long/coul/long long long {} 
pair_modify mix geometric tail no shift no
kspace_style pppm/disp 1.0e-5
kspace_modify force/disp/real 1.0e-5
kspace_modify force/disp/kspace 1.0e-5
""".format(sim_dict['cutoff']))

        else:
            if charge_interactions == 'long-range':
                outfile.write("""
    
pair_style lj/cut/coul/long {} {}
pair_modify mix geometric tail no shift yes
kspace_style pppm 1.0e-4
    """.format(sim_dict['cutoff'], sim_dict['cutoff_coul']))
            elif charge_interactions == 'cutoff':
                outfile.write("""
    
pair_style lj/cut/coul/cut {} {}
pair_modify mix geometric tail no shift yes
kspace_style pppm 1.0e-4
    """.format(sim_dict['cutoff'], sim_dict['cutoff_coul']))
                
            elif charge_interactions == 'no':
                outfile.write("""
    
pair_style lj/cut {}
pair_modify mix geometric tail no shift yes
    """.format(sim_dict['cutoff']))
            else:
                raise Exception('Charge interaction scheme not implemented')

        outfile.write("""
bond_style {}
angle_style {}
dihedral_style {}
""".format(info_dict['bond_style'], info_dict['angle_style'], info_dict['dihedral_style']))


    write_coeffs(info_dict, file)

    with open(file, 'a') as outfile:
        if force_field == 'all-atoms':
            outfile.write("""
special_bonds lj 0.0 0.0 0.5""")
        elif force_field == 'united-atoms':
            outfile.write("""
special_bonds lj 0.0 0.0 0.0""")
        
        outfile.write("""
        
################################################################################################# 

timestep """+str(sim_dict['timestep'])+"""
neigh_modify every 1 check yes

# Create a new fix for the second part of the simulation

compute atompe all pe/atom
compute pe_tot all reduce ave c_atompe

thermo $o
thermo_style custom step temp ke pe vol

dump out all yaml 1 dump_*.yaml id type x y z fx fy fz 
dump_modify out time yes units yes thermo yes format 1 %5d every $o

run 0
        """)

def write_input_single_point_ace(file, sim_dict, info_dict, mapping):
    key_val = {
               'freq_outputs': 1000,
               'pot_file': 'output_potential.yaml',
               'asi_file': 'output_potential.asi',
               'freq_outputs_gamma': 1,
               'stop_gamma':25,
               'write_gamma': 1,
               'seed' : 42,
               'force_field' : 'all-atoms'
    }
    
    if sim_dict == None:
        sim_dict = {}
        
    for k in key_val.keys():
        if k not in sim_dict.keys():
            sim_dict[k] = key_val[k]

    force_field = sim_dict['force_field']

    # auch wenn eine Datei schon vorhanden ist wird diese überschrieben
    with open(file, 'w') as outfile:
        # alles was hier steht kommt in das input file 
        outfile.write("""
# LAMMPS input script
# Define the number of atoms

# Set the simulation box size

# Set the output frequency
variable o equal """+str(sim_dict['freq_outputs'])+"""

# Set the unit style
units metal

atom_style full

# Create a simulation box
read_data data.lammps
        """)

    write_masses(info_dict, file)
        
    with open(file, 'a') as outfile:
        outfile.write("""
delete_bonds all multi remove
special_bonds lj 1.0 1.0 1.0

pair_style  pace/extrapolation 
pair_coeff  * * """+str(sim_dict['pot_file'])+""" """+str(sim_dict['asi_file'])+""" """+str(mapping)+"""
################################################################################################# 

timestep """+str(sim_dict['timestep'])+"""
neigh_modify every 1 check yes

# Create a new fix for the second part of the simulation

compute atompe all pe/atom
compute pe_tot all reduce ave c_atompe

thermo $o

# compute per-atom extrapolation grade every $o steps
fix pace_gamma all pair """+str(sim_dict['freq_outputs_gamma'])+""" pace/extrapolation gamma 1
# compute maximum extrapolation grade over complete structure
compute max_pace_gamma all reduce max f_pace_gamma

# dump extrapolative structures if c_max_pace_gamma > 5, skip otherwise, check every freq_outputs steps 
variable dump_skip equal "c_max_pace_gamma < """+str(sim_dict['write_gamma'])+""""
dump pace_dump all custom """+str(sim_dict['freq_outputs_gamma'])+""" extrapolative_structures.dump id type x y z f_pace_gamma
dump_modify pace_dump skip v_dump_skip

thermo_style custom step temp ke pe vol c_max_pace_gamma

dump out all yaml 1 dump_*.yaml id type x y z fx fy fz
dump_modify out time yes units yes thermo yes format 1 %5d every $o

run 0
        """)
