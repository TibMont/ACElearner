import os
import shutil
import numpy as np
import pandas as pd

import yaml
import subprocess

from ase import Atoms
from pyace import PyACECalculator
from tqdm import tqdm

def read_lmp_yaml(file, read_dist=False, atom_types=[], energy_per_atom=True):
    with open(file, 'r') as file:
        text = yaml.safe_load(file)
    df = pd.DataFrame(text['data'], columns=text['keywords'])
    forces = np.array(df[['fx', 'fy', 'fz']])
    pos = np.array(df[['x', 'y', 'z']])
    types = np.array(df[['type']])
    id = np.array(df['id'])
    s = np.argsort(id)
    pos = pos[s]
    forces = forces[s]
    types = types[s]
    if read_dist == True:
        dist = np.sqrt(np.sum((pos[0]-pos[1])**2))
    cell = np.array(text['box'])[:,1]-np.array(text['box'])[:,0]
    pbc = np.array(text['boundary'])[:3]
    pbc = pbc=='p'
    n_atoms = np.array(text['natoms'])
    e_key = np.where(np.array(text['thermo'][0]['keywords']) == 'PotEng')[0][0]
    if energy_per_atom == False:
        e_pot = np.array(text['thermo'][1]['data'][e_key])*n_atoms
    else:
        e_pot = np.array(text['thermo'][1]['data'][e_key])

    gamma = False
    if 'c_max_pace_gamma' in np.array(text['thermo'][0]['keywords']):
        gamma_key = np.where(np.array(text['thermo'][0]['keywords']) == 'c_max_pace_gamma')[0][0]
        gamma_max = np.array(text['thermo'][1]['data'][gamma_key])
        gamma = True
        
    atom_types = np.array(atom_types)
    symbols = []
    for t in types:
        symbols.append(atom_types[t[0]-1])

    a = Atoms(cell=cell, positions=pos, pbc=pbc, symbols=symbols)
    columns = ['energy', 'forces', 'ase_atoms', 'energy_corrected']
    if read_dist == True:
        if gamma:
            dict = {'energy':[e_pot], 'forces': [forces], 'ase_atoms': [a], 'energy_corrected': [e_pot], 
                    'dist': [dist], 'gamma_max': [gamma_max]}
        else:
            dict = {'energy':[e_pot], 'forces': [forces], 'ase_atoms': [a], 'energy_corrected': [e_pot], 'dist': [dist]}
    else:
        if gamma:
            dict = {'energy':[e_pot], 'forces': [forces], 'ase_atoms': [a], 'energy_corrected': [e_pot], 'gamma_max': [gamma_max]}
        else:
            dict = {'energy':[e_pot], 'forces': [forces], 'ase_atoms': [a], 'energy_corrected': [e_pot]}

    df = pd.DataFrame(dict)
    return df

def run_simulations(input_file_iter, main_path, structure_path, lmp_file, write_input, overwrite=False, **kwargs):
    os.chdir(main_path)
    lammps_input_file = 'lammps.in'
    
    #Create structure directory
    if os.path.isdir(structure_path):
        if overwrite == True:
            shutil.rmtree(structure_path)
            print('Overwriting directory')
            os.mkdir(structure_path)
        else:
            os.chdir('..')
            raise Exception('Directory exists already. Set overwrite=True or select another structure path.')
    else:
        os.mkdir(structure_path)
    
    #Create simulations
    for iter in tqdm(input_file_iter):
        os.chdir(main_path+'/'+structure_path)
        dir_name = 'iter_{}'.format(np.round(iter,3))
        if not os.path.isdir(dir_name):
            os.mkdir(dir_name)
        os.chdir(dir_name)
    
    
        write_input(iter, file=lammps_input_file, **kwargs)
        result = subprocess.call('{} -in {}'.format(lmp_file, lammps_input_file), shell=True, stdout=subprocess.PIPE)
    os.chdir(main_path)

def read_simulations(input_file_iter, main_path, structure_path, read_dist=False, atom_types=['H']):
    
    df = pd.DataFrame()
    
    for iter in tqdm(input_file_iter):
        os.chdir(main_path+'/'+structure_path)
        dir_name = 'iter_{}'.format(np.round(iter,3))
        os.chdir(dir_name)
        df_temp = read_lmp_yaml('dump.yaml', read_dist=read_dist, atom_types=atom_types)
        df = pd.concat([df, df_temp])
    
    os.chdir(main_path)
    df = df.reset_index(drop=True)

    return df

def read_simulations_one_dir(input_file_iter, main_path, structure_path, read_dist=False, atom_types=['H']):
    
    df = pd.DataFrame()
    
    for iter in tqdm(input_file_iter):
        os.chdir(main_path+'/'+structure_path)
        df_temp = read_lmp_yaml('dump_{}.yaml'.format(iter), read_dist=read_dist, atom_types=atom_types)
        df = pd.concat([df, df_temp])
    
    os.chdir(main_path)
    df = df.reset_index(drop=True)

    return df

def df_to_pickle(df, name):
    df.to_pickle(name, compression='gzip', protocol=4)

def filter_energy(df, min_energy_diff=0.01, max_dist=0.01):
    eng = df['energy']
    r = df['dist']

    filtered_r = [r[0]]
    filtered_eng = [eng[0]]
    indices = [0]
    
    for i in range(1, len(r)):
        if abs(eng[i]-filtered_eng[-1]) > min_energy_diff or abs(r[i]-filtered_r[-1]) > max_dist:
            filtered_r.append(r[i])
            filtered_eng.append(eng[i])
            indices.append(i)

    print("Remaining structures: {}".format(len(indices)))
    filtered_indices = np.array(indices, dtype=np.int16)

    return filtered_indices