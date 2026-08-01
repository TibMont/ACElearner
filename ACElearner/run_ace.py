import os
import pandas as pd

from copy import deepcopy

from ACElearner import utils
from ACElearner import sim
from ACElearner import pace

from ACElearner.al_utils import start_job_pace, check_ace_finished, filter_df

import subprocess

import glob
import re

def check_extrapolated_structures(sim_path, addition_step, n_add_chain):
    """ Check if extrapolated structures are found in test simulations 

    Parameters:
    -----------
    sim_path : str
        Path in which simulation subdirectories are located
    addition_step : int
        Current step in molecule addition scheme
    n_add_chain : list
        List which stores information when to add more molecules

    Returns
    -------
    data_new : pd.DataFrame
        Extrapolated data which was found
    skip_fitting : bool
        False if extrapolated structures are found, True if no extrapolative structures are found. 
        None if no extrapolative are found and maximum number of molecules is already added to test simulations.
    """

    pattern = os.path.join(sim_path, 'selected*.pkl.gz')
    selection_files = glob.glob(pattern)

    if not selection_files:
        data_new = None
        #If no extrapolative structures exist, add more chains to the test simulation earlier or exit AL loop.
        if addition_step < len(n_add_chain):
            print('No extrapolative structures are found. Adding additional chains to test simulation', flush=True)
            return data_new, True
        else: 
            print('No extrapolative structures are found and maximum number of chains was added. Exiting Active Learning Loop!', flush=True)
            return data_new, None

    # Sort numerically if filenames contain numbers like selected_0.pkl.gz
    def extract_number(fname):
        match = re.search(r'selected_(\d+)\.pkl\.gz$', fname)
        return int(match.group(1)) if match else -1

    selection_files = sorted(selection_files, key=extract_number)

    # Read and concatenate
    dfs = [
        pd.read_pickle(f, compression='gzip')
        for f in selection_files
    ]

    data_new = pd.concat(dfs, ignore_index=True)

    print('Found {} extrapolated structures in {} files from previous iteration.'.format(len(data_new), len(selection_files)), flush=True)
    return data_new, False    


def unite_data(data_old, data_collected, params_dict):
    """ Unite pandas data frames using exclusion criteria for maximum energy and forces of individual frames.
    Information is stored in params_dict['general']['max_force'] and params_dict['general']['max_energy']
    
    
    Parameters:
    -----------
    data_old : pd.DataFrame
        Data Frame 1
    data_collected: pd.DataFrame
        Data Frame 2
    params_dict : dict
        Parameter dictionary, which contains exclusion criteria

    Returns
    -------
    data : pd.DataFrame
        Combined Data Frame
    """
    max_force = params_dict['general']['max_force'] 
    max_energy = params_dict['general']['max_energy'] 

    data = pd.concat([data_old, data_collected])
    data = data.reset_index(drop=True)
    data, data_out = filter_df(data, max_f = max_force, max_e = max_energy)
    print('Filtered out data: {}'.format(len(data_out)), flush=True)
    print(data_out, flush=True)
    data = data.reset_index(drop=True)

    return data
            
def fit_potential(i, iteration_dir, data, params_dict, appendix='', random_state_mod=0):
    """ Fit an ACE potential to given data """

    settings_dict = deepcopy(params_dict['pace'])
    waiting_time_ace = params_dict['general']['waiting_time_ace']
    ace_mem = params_dict['general']['memory_ace']
    ace_tasks = params_dict['general']['tasks_ace']
    settings_dict['seed'] = settings_dict['seed']+random_state_mod
    slurm_config = params_dict['general']['slurm_config']
    
    print('Fitting potential...', flush=True)
    potential_path = os.path.join(iteration_dir, 'potential{}'.format(appendix))
    ok = utils.create_dir(potential_path, overwrite=False, raise_error=False)
    if ok:
        sim.df_to_pickle(data, potential_path+"/my_data_sim.pckl.gzip")
        os.chdir(potential_path)
        pace.write_pacemaker_input(os.path.join(potential_path, 'fit.yaml'), settings_dict, mode=settings_dict['mode'])

        input_yaml = 'fit.yaml'
        start_job_pace(input_yaml, name='PACE_iter_{}'.format(i), slurm_config=slurm_config)
        check_ace_finished(potential_path, max_time = waiting_time_ace)
        print('Done.', flush=True)
    
        #print('Calculate active set...', flush=True)
        #subprocess.call("pace_activeset -d fitting_data_info.pckl.gzip output_potential.yaml", shell=True)
        print('Done.', flush=True)
    else:
        print('Potential already fitted. Skip the fit now.')