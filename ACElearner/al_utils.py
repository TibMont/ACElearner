import os
import shutil
import numpy as np
import pandas as pd
from copy import deepcopy

from ACElearner import sim
from ACElearner import slurm

import time as time

def start_job_pace(input_yaml, name, slurm_config):
    placeholders = {
                    "job_name" : name,
                    "input_file" : input_yaml  
    }
    
    text = slurm.generate_slurm(
        program='pace',
        output_path='run.slurm',
        config_path=slurm_config,
        **placeholders
        )

    os.system("sbatch run.slurm")

def check_ace_finished(path, max_time=4):
    #max_time in hours
    max_time = max_time*3600
    log_file = os.path.join(path, 'output_potential.asi')
    start_time = time.time()
    while True:
        if os.path.isfile(log_file):
            return True
        end_time = time.time()
        if end_time-start_time > max_time:
            return False
        time.sleep(10)

def filter_df(df, max_f = 10, max_e = 0.3):
    idx = []

    idx_out = []
    for i in range(len(df)):
        d = df.iloc[i]

        if np.max(np.abs(d['energy'])) < max_e*len(d['forces']):
            if np.max(np.abs(d['forces'])) < max_f: 
                idx.append(i)
            else:
                idx_out.append(i)
        else:
            idx_out.append(i)
    idx = np.array(idx)
    idx_out = np.array(idx_out)
    return df.iloc[idx], df.iloc[idx_out]

def select_random_structures(data_in, n_structures, random_state=None):
    rng = np.random.default_rng(random_state)
    data = deepcopy(data_in)
    data = data.reset_index(drop=True)
    n_max = len(data)
    if n_structures > n_max:
        print('Only {} structures available. Choose this number instead of requested {} structures'.format(n_max, n_structures))
        n_structures = n_max
    all_indices = np.array(data.index)
    idx = rng.choice(all_indices, n_structures, replace=False)
    return data.iloc[idx]

