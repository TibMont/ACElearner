import os
import shutil
import numpy as np
import pandas as pd
from copy import deepcopy

from ACElearner import sim
from ACElearner import slurm

import time as time

from os import listdir
from os.path import isfile, join

def start_job_lammps(lmp_path, lmp_file, name, slurm_config=None):

    placeholders = {
        "job_name" : name,
        "lmp_file" : lmp_path,
        "input_file" : lmp_file  
    }
    
    text = slurm.generate_slurm(
        program='lammps',
        output_path='run.slurm',
        config_path=slurm_config,
        **placeholders
        )

    os.system("sbatch run.slurm")

def read_simulations(structure_path, read_dist=False, atom_types=['C', 'C', 'H']):
    
    df = pd.DataFrame()
    
    dumpfiles = [join(structure_path, f) for f in listdir(structure_path) if isfile(join(structure_path, f)) and '.yaml' in f]

    for file in dumpfiles:
        df_temp = sim.read_lmp_yaml(file, read_dist=read_dist, atom_types=atom_types)
        df = pd.concat([df, df_temp])
    
    df = df.reset_index(drop=True)

    return df

def check_lmp_finished(path, max_time=10):
    #max time in minutes
    max_time = max_time*60
    log_file = os.path.join(path, 'log.lammps')
    start_time = time.time()
    while True:
        if os.path.isfile(log_file):
            with open (log_file, 'r') as file:
                lines = file.readlines()
            if len(lines) > 0:
                if 'Total wall time' in lines[-1]:
                    return True

        else:         
            time.sleep(1)
        end_time = time.time()
        if end_time-start_time > max_time:
            return False