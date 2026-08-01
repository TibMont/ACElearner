import os
import pandas as pd

from copy import deepcopy

from ACElearner import utils

from ACElearner.topology import generate_molecule_topology
from ACElearner.write_structure_file import write_mol_file

from ACElearner.lmp_input import write_input
from ACElearner.lammps_utils import start_job_lammps, read_simulations, check_lmp_finished
from ACElearner.gpaw_utils import start_job_gpaw, collect_gpaw, check_gpaw_finished

from ACElearner.al_utils import filter_df

def initialization(iteration_dir, atom_types, params_dict):
    """ Perform initial reference calculations to start active learning 

    Parameters
    ----------
    ref_dir : str
        Directory name
    atom_types : str
        Atom type numbering
    params_dict : dict
        Parameter dictionary
        
    Returns
    -------
    data : pd.DataFrame
        Initial data for active learning
    """

    gpaw = params_dict['general']['gpaw']

    print('Creating reference structures...', flush=True)
    ref_dir = os.path.join(iteration_dir, 'reference_structures')

    #Do MD-simulations as initial reference
    perform_lammps_initial_reference(ref_dir, params_dict)

    #Collect data
    data = collect_lammps_initial_reference(ref_dir, atom_types, params_dict)

    #Recalculate md-snapshots with gpaw if necessary
    if gpaw:
        data_gpaw = collect_gpaw_initial_reference(ref_dir, data, params_dict)
        return data_gpaw
    else:
        return data

def perform_lammps_initial_reference(ref_dir, params_dict):
    """ Perform initial lammps reference calculations.
    Parameters:
    -----------
    ref_dir : str
        Directory name
    params_dict : dict
        Parameter dictionary
    """
    
    n_mols = params_dict['general']['n_mols']
    random_state = params_dict['general']['random_state']
    use_random_coords = params_dict['general']['use_random_coords']
    waiting_time_lmp = params_dict['general']['waiting_time_lmp'] 
    working_dir_name = params_dict['general']['working_dir_name'] 
    lammps = params_dict['general']['lammps']
    sim_time_lmp = int(waiting_time_lmp - 1) 
    sim_dict_default = params_dict['initialisation']
    temperature_sweep = params_dict['general']['temps']
    force_field = sim_dict_default['force_field']
    ff_file = params_dict['general']['force_field_file']
    rules_file = params_dict['general']['atom_type_rules']
    slurm_config = params_dict['general']['slurm_config']
    
    for mol in n_mols:
        for temp in temperature_sweep:
            sim_dict = deepcopy(sim_dict_default)
            sim_dict['n_mols'] = mol
            sim_dict['v_temp'] = temp
            
            file='lammps.in'        
            path = os.path.join(ref_dir, '{}_mol'.format(mol), 'T_{}'.format(temp))
            ok = utils.create_dir(path, raise_error=False)
            if ok:
                os.chdir(path)
                info_dict = generate_molecule_topology(smiles=sim_dict_default['smiles'], topology_type=force_field, 
                                                       ff_file=ff_file, rules_file=rules_file, use_random_coords=use_random_coords,
                                                       random_state=random_state)
                write_mol_file(info_dict, outfile='mol.txt')

                write_input(file, sim_dict, info_dict)
                start_job_lammps(lammps, file, 'LMP_ref_{}'.format(working_dir_name), slurm_config=slurm_config)
            else:
                print('Initial simulations already performed', flush=True)

def collect_lammps_initial_reference(ref_dir, atom_types, params_dict):
    """ Collect data from initial lammps reference calculations.
    Parameters:
    -----------
    ref_dir : str
        Directory name
    atom_types:
        Atom type numbering
    params_dict : dict
        Parameter dictionary

    Returns
    -------
    data : pd.DataFrame
        Initial data for active learning
    """

    n_mols = params_dict['general']['n_mols']
    temperature_sweep = params_dict['general']['temps']
    
    waiting_time_lmp = params_dict['general']['waiting_time_lmp']
    mapping = params_dict['general']['mapping']
    max_force = params_dict['general']['max_force'] 
    max_energy = params_dict['general']['max_energy'] 
    
    data = pd.DataFrame()
    for mol in n_mols:
        for temp in temperature_sweep:
            path = os.path.join(ref_dir, '{}_mol'.format(mol), 'T_{}'.format(temp))
            check_lmp_finished(path, max_time = waiting_time_lmp)
            d = read_simulations(path, atom_types=[m for m in mapping.replace(' ', '')])
            data = pd.concat([data, d])
    data = data.reset_index(drop=True)
    data, data_out = filter_df(data, max_f = max_force, max_e = max_energy)
    print('Filtered out data: {}'.format(len(data_out)), flush=True)
    print(data_out, flush=True)
    data = data.reset_index(drop=True)

    return data

def collect_gpaw_initial_reference(ref_dir, data, params_dict):
    """ Re-evaluate frames from initial Lammps calculations with gpaw
    Parameters:
    -----------
    ref_dir : str
        Directory name
    data : pd.DataFrame
        Data Frame containing information about the selected structures, which should be re-evaluated.
    params_dict : dict
        Parameter dictionary

    Returns
    -------
    data : pd.DataFrame
        Initial data for active learning
    """
    
    package_dir = os.path.dirname(os.path.abspath(__file__))
    path_gpaw = os.path.join(ref_dir, 'gpaw')

    gpaw_waiting_time = params_dict['gpaw']['waiting_time']

    slurm_config = params_dict['general']['slurm_config']
    
    for k in range(len(data)):
        path_frame = os.path.join(path_gpaw, 'frame_{}'.format(k))
        ok = utils.create_dir(path_frame, overwrite=False, raise_error=False)
        if ok:
            pd.DataFrame(data.iloc[k]).T.to_pickle(os.path.join(path_frame, 'initial_structures.pckl.gzip'), 
                                                   compression='gzip', protocol=4)
            os.chdir(path_frame)
            start_job_gpaw(os.path.join(package_dir, 'execute_gpaw.py'), 'GPAW_ref_{}'.format(k), 
                                      slurm_config = slurm_config)
        else:
            print('GPAW calculations already done', flush=True)

    for k in range(len(data)):
        path_frame = os.path.join(path_gpaw, 'frame_{}'.format(k))
        check_gpaw_finished(path_frame, max_time=8)
    data = collect_gpaw(path_gpaw).reset_index(drop=True) 

    return data

