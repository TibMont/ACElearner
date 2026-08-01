import os
import pandas as pd

from ACElearner import utils

from ACElearner.topology import get_mol_topology
from ACElearner.write_structure_file import write_lmp_structure

from ACElearner.lammps_utils import start_job_lammps, read_simulations, check_lmp_finished

from ACElearner.lmp_input import write_input_single_point, write_input_single_point_ace
from ACElearner.volume_scan import get_smiles_from_ase

def perform_lammps_reference_calculations(iteration_dir, data_new, info_dict, params_dict):
    """ Perform reference calculations using Lammps """
    
    waiting_time_lmp = params_dict['general']['waiting_time_lmp'] 
    lammps = params_dict['general']['lammps']
    sim_time_lmp = int(waiting_time_lmp - 1) 
    sim_dict_default = params_dict['initialisation']
    force_field = sim_dict_default['force_field']
    volume_dict = params_dict['volume_scan']
    ff_file = params_dict['general']['force_field_file']
    rules_file = params_dict['general']['atom_type_rules']
    slurm_config = params_dict['general']['slurm_config']
    
    print('Setting up reference calculations...', flush=True)
    eval_path = os.path.join(iteration_dir, 'extrapolated_structures')
    except_list = []
    for k in range(len(data_new)):
        d_new = data_new.iloc[k]
        ev_path = os.path.join(eval_path, 'frame_{}'.format(k))
        ok_extrapolated = utils.create_dir(ev_path, raise_error=False)
        if ok_extrapolated:
            os.chdir(ev_path)
            file = 'lammps.in'
            if info_dict == 'infer':
                #try:
                smiles_infered = get_smiles_from_ase(d_new['ase_atoms'], bond_numbers = volume_dict['bond_numbers'], 
                                                     bond_cutoffs=volume_dict['bond_cutoffs'])
                info_dict_infered = get_mol_topology(smiles_infered, topology_type=force_field, 
                                                     ff_file=ff_file, rules_file=rules_file)
                write_lmp_structure('data.lammps', d_new['ase_atoms'], info_dict_infered)
                write_input_single_point(file, sim_dict_default, info_dict_infered)

                #except:
                #    print('Topology for frame {} could not be infered'.format(k), flush=True)
                #    except_list.append(k)
            else:
                write_lmp_structure('data.lammps', d_new['ase_atoms'], info_dict)
                write_input_single_point(file, sim_dict_default, info_dict)
            if k not in except_list:
                start_job_lammps(lammps, file, 'LMP_eval_{}'.format(k), slurm_config=slurm_config)
        else:
            print('Reference calculations already done. Skipping them now.', flush=True)

    return except_list

def perform_lammps_ace_sp_calculations(iteration_dir, data_new, info_dict, params_dict):
    """ Perform reference calculations using Lammps with a fitted ACE potential """
    
    waiting_time_lmp = params_dict['general']['waiting_time_lmp'] 
    lammps = params_dict['general']['lammps']
    sim_time_lmp = int(waiting_time_lmp - 1) 
    sim_dict_default = params_dict['simulation']
    mapping = params_dict['general']['mapping']
    force_field = sim_dict_default['force_field']
    volume_dict = params_dict['volume_scan']
    ff_file = params_dict['general']['force_field_file']
    rules_file = params_dict['general']['atom_type_rules']
    slurm_config = params_dict['general']['slurm_config']
    
    print('Setting up reference calculations...', flush=True)
    eval_path = os.path.join(iteration_dir, 'extrapolated_structures')
    for k in range(len(data_new)):
        d_new = data_new.iloc[k]
        ev_path = os.path.join(eval_path, 'frame_{}'.format(k))
        ok_extrapolated = utils.create_dir(ev_path, raise_error=False)
        if ok_extrapolated:
            if info_dict == 'infer':
                smiles_infered = get_smiles_from_ase(d_new['ase_atoms'], bond_numbers = volume_dict['bond_numbers'], 
                                     bond_cutoffs=volume_dict['bond_cutoffs'])
                info_dict_infered = get_mol_topology(smiles_infered, topology_type=force_field, 
                                                     ff_file=ff_file, rules_file=rules_file)
                write_lmp_structure('data.lammps', d_new['ase_atoms'], info_dict_infered)
            os.chdir(ev_path)
            file = 'lammps.in'
            write_lmp_structure('data.lammps', d_new['ase_atoms'], info_dict)
            write_input_single_point_ace(file, sim_dict_default, info_dict, mapping)
            start_job_lammps(lammps, file, 'LMP_eval_{}'.format(k), slurm_config=slurm_config)
        else:
            print('Reference calculations already done. Skipping them now.', flush=True)

def collect_lammps_reference_calculations(iteration_dir, data_new, params_dict, except_list):
    """ Collecte data from Lammps reference calculations """

    waiting_time_lmp = params_dict['general']['waiting_time_lmp'] 

    mapping = params_dict['general']['mapping']
    atom_types = [m for m in mapping.replace(' ' ,'')]
    
    print('Waiting for LAMMPS reference calculations...', flush=True)
    eval_path = os.path.join(iteration_dir, 'extrapolated_structures')
    data_collected = pd.DataFrame()
    for k in range(len(data_new)):
        if k in except_list:
            pass
        else:
            ev_path = os.path.join(eval_path, 'frame_{}'.format(k))
            check_lmp_finished(ev_path, max_time = waiting_time_lmp)
            d = read_simulations(ev_path, atom_types=[m for m in mapping.replace(' ', '')])
            data_collected = pd.concat([data_collected, d])
    print('All calculations finished.', flush=True)
    print('Collect the data...', flush=True)
    data_collected = data_collected.reset_index(drop=True)

    return data_collected