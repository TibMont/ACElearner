"""
Utilities to enable GPAW calculations
"""

import os
from os import listdir
from os.path import isfile, join, isdir

import pandas as pd
import time as time

from ACElearner import slurm

def start_job_gpaw(gpaw_file, name, slurm_config):
    placeholders = {
                    "job_name" : name,
                    "input_file" : gpaw_file  
                }

    text = slurm.generate_slurm(
    program='gpaw',
    output_path='run.slurm',
    config_path=slurm_config,
    **placeholders
    )
    os.system("sbatch run.slurm")

def collect_gpaw(path):

    def get_gpaw_files(path):
        gpaw_all = []
        dirs = [os.path.join(path, f) for f in listdir(path) if isdir(join(path, f))]

        #If no subdirectories exist, look in this directory
        if len(dirs) == 0:
            dirs = [path]
            
        for d in dirs:
            onlyfiles = [join(d, f) for f in listdir(d) if isfile(join(d, f))]
            gpaw_out = [file for file in onlyfiles if 'gzip' in file and 'initial_structures' not in file]
            gpaw_all += gpaw_out
        return gpaw_all

    
    #print('Collect GPAW calculations')
    files = get_gpaw_files(path)
    files.sort()

    df = pd.DataFrame()
    for file in files:
        df_tmp = pd.read_pickle(file, compression='gzip')
        df = pd.concat([df, df_tmp])

    return df

def check_gpaw_finished(path, max_time=2):
    #max time in hours
    max_time = max_time*60*60
    output_file = os.path.join(path, 'structure_0.pckl.gzip')
    start_time = time.time()
    while True:
        if os.path.isfile(output_file):
            return True
        end_time = time.time()
        if end_time-start_time > max_time:
            return False
        time.sleep(10)
