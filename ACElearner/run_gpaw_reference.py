import os
import pandas as pd

from ACElearner import utils
from ACElearner.gpaw_utils import start_job_gpaw, collect_gpaw, check_gpaw_finished


def perform_gpaw_reference_calculations(iteration_dir, data_new, params_dict):
    """ Perform reference calculations using GPAW """

    package_dir = os.path.dirname(os.path.abspath(__file__))

    slurm_config = params_dict['general']['slurm_config']
    
    print('Setting up reference calculations...', flush=True)
    eval_path = os.path.join(iteration_dir, 'extrapolated_structures')
    for k in range(len(data_new)):
        d_new = data_new.iloc[k]
        ev_path = os.path.join(eval_path, 'frame_{}'.format(k))
        ok_extrapolated = utils.create_dir(ev_path, raise_error=False)
        if ok_extrapolated:
            os.chdir(ev_path)

            data = pd.DataFrame()
            data['energy'] = None
            data['forces'] = None
            data['ase_atoms'] = [d_new['ase_atoms']]
            data['energy_corrected'] = None
            data.to_pickle(os.path.join(ev_path, 'initial_structures.pckl.gzip'), 
                                               compression='gzip', protocol=4)
            start_job_gpaw(os.path.join(package_dir, 'execute_gpaw.py'), 'GPAW_ref_{}'.format(k), slurm_config=slurm_config)
        else:
            print('Reference calculations already done. Skipping them now.', flush=True)

def collect_gpaw_reference_calulations(iteration_dir, data_new, params_dict):
    """ Collect data from GPAW reference calculations """
        
    gpaw_waiting_time = params_dict['gpaw']['waiting_time']
    
    print('Waiting for GPAW reference calculations...', flush=True)
    eval_path = os.path.join(iteration_dir, 'extrapolated_structures')
    for k in range(len(data_new)):
        ev_path = os.path.join(eval_path, 'frame_{}'.format(k))
        check_gpaw_finished(ev_path, max_time=gpaw_waiting_time)
    print('All calculations finished.')
    print('Collect the data...')
    data_collected = collect_gpaw(eval_path).reset_index(drop=True)

    return data_collected
