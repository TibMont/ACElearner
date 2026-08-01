import os
import numpy as np
import pandas as pd

from ACElearner import sim

from ACElearner.run_initialization import initialization
from ACElearner.run_lammps_reference import perform_lammps_reference_calculations, collect_lammps_reference_calculations
from ACElearner.run_gpaw_reference import perform_gpaw_reference_calculations, collect_gpaw_reference_calulations
from ACElearner.run_ace import check_extrapolated_structures, unite_data, fit_potential
from ACElearner.run_lammps_test import perform_test_simulations, collect_test_simulations

from ACElearner.handle_yaml import load_yaml_config, merge_with_defaults, replace_none, create_absolute_paths

from ACElearner.al_utils import check_ace_finished, filter_df, select_random_structures

from ACElearner.volume_scan import volume_scan, get_smiles_from_ase
from ACElearner.topology import generate_molecule_topology

def load_default_settings():
    """ Load default parameters """
    package_dir = os.path.dirname(os.path.abspath(__file__))
    defaults_path = os.path.join(package_dir, 'templates', 'defaults.yaml')
    default_values = load_yaml_config(defaults_path)
    return default_values

def create_volume_scan_data(data_in, params_dict, random_selection=True, **kwargs):
    """ From given data select random frames to perform volume scans with them """

    n_structures = params_dict['volume_scan']['n_structures']
    scaling_range = params_dict['volume_scan']['scaling_range']
    n_data = params_dict['volume_scan']['n_data_points']
    bond_numbers = params_dict['volume_scan']['bond_numbers']
    bond_cutoffs = params_dict['volume_scan']['bond_cutoffs']
    random_state = params_dict['general']['random_state'] 

    if random_selection:
        selected_for_scan = select_random_structures(data_in, n_structures, random_state)
    else:
        selected_for_scan = data_in.iloc[:n_structures]
    scan_structures = pd.DataFrame()
    for s in range(len(selected_for_scan)):
        atoms = selected_for_scan.iloc[s]['ase_atoms']
        scaled_atoms = volume_scan(atoms, scaling_range, n_data, bond_numbers = bond_numbers, bond_cutoffs=bond_cutoffs, **kwargs)
        scan_structures = pd.concat([scan_structures, scaled_atoms])
    scan_structures = scan_structures.reset_index(drop=True)
    
    return scan_structures
    

def run_active_learning(yaml_file):
    """ Run the active learning. All parameters are stored in a yaml-file.
    
    !IMPORTANT: To modify the behaviour of GPAW calculations, please modify the execute_gpaw.py script. 
    As standard, GPAW uses PW mode with an upper energy cutoff of 700 eV. As an exchange-correlation functional GPAW uses PBE by standard.
    Please compile GPAW together with libxc to enable more xc-functionals.
    
    Most important yaml-file parameters:

    general : dict

        working_dir_name : str
            Name of the working directory in which all information is stored
        lammps : str
            Path to lammps executable
        initial_iteration : int
            Initial iteration from which AL is started
        max_iterations : int
            Number of maximum AL iterations
        test_simulations : int
            Number of test simulations per AL iteration
        n_select_al : int
            Maximum number of extrapolative structures to select for retraining per AL iteration
        mapping : str
            Number to atoms mapping, e.g. having atom types 1 2 3 in lammps simulation, the mapping can read "C C H". 

        iter_add_chain : list
            For which iteration to add more chains to the test simulations. The number is given by n_add_chain.
        n_add_chain : list
            How many molecules to use in test simulations. The iteration is given by iter_add_chain.
    
        gpaw : bool
            Whether to perform GPAW reference calculations. If False, Lammps is also used for reference.
        perform_volume_scan : bool
            Whether to perform volume scans for extrapolative structures that are found

    initialisation : dict

        smiles : 'str'
            SMILES string of the molecule for which a potential should be trained.
        v_temp : int
            Temperature for initial MD simulation from which snapshots are taken as initial data.

    pace : dict 
        particles : list of strings
            'Atom types which are present, e.g. ['C', 'H']
        cut_off : float
            Cutoff radius for training the potential
        nradmax_by_orders : list
            Basis function choice
        lmax_by_orders : list
            Basis function choice

    simulation : dict
        box_length : float
            Box length of cubic simulation for for test simulations
        n_mols : int
            Number of molecules in test simulations. This can be dynamically adjusted using
            iter_add_chain and n_add_chain options.
        write_gamma : float
            Lower limit for extrapolation grade for which structures are written down.
        stop_gamma : float
            Upper limit for extrapolation grade for which structures are written down. 
            If gamma exceeds stop_gamma, the simulation is interrupted. 

    gpaw : dict
        tasks : int
            Number of tasks for parallel gpaw calculations.
        memory : int
            Memory in GB required by parallel gpaw calculations.
        time_limit : int
            Time limit in h set for gpaw calculations.
        waiting_time : int
            Time in h to wait for gpaw calculations to finish before continuing.
        queue : str
            Name of the queue which to use on an HPC cluster for gpaw calculations

    volume_scan : dict
        volume_scan_mode : 'str'
            Choose between 'interval', 'steps' and 'final'. 
            For 'interval' perform volume scans every xth iterations.
            For 'steps' perform volume scans for given iterations.
            For 'final' perform volume scans at the end.
        volume_scan_steps : int, list
            Behaviour depends on volume_scan_mode. Specify when to perform volume scans.
        n_structures : int
            Number of randomly selected structures for volume scans. For volume_scan_mode 'interval' and 'steps'
            structures are selected from extrapolated structures of a given iteration.
            For volume_scan_mode 'final' structures are selected from all structures in the data set.
        n_data_points : int
            Number of data points for volume scan.
        scaling_range : list
            Upper and lower scaling factor for volume scaling in volume scans.
        bond_numbers : list
            List for which atom types to search for bonds to ensure correct handling of pbc.
            E.g. [[1,6], [6,6]] means that bonds between H and C and between C and C are taken into account.
        bond_cutoffs: list
            Cutoff radius for bonds between atoms defined in bond_numbers. E.g for bond_numbers [[1,6], [6,6]]
            we might specify bond_cutoffs as [1.3, 1.8].
        

    Parameters:
    -----------
    yaml_file : str
        Path to the yaml file
    """

    # Load main configuration
    config_data = load_yaml_config(yaml_file)
    
    # Load defaults
    default_values = load_default_settings()
    
    # Merge configurations
    params_dict = merge_with_defaults(config_data, default_values)
    params_dict = replace_none(params_dict)
    params_dict = create_absolute_paths(params_dict)


    #Relative paths to absolute paths
    if params_dict['initialisation']['force_field'] != params_dict['simulation']['force_field']:
        raise Exception('Different force fields specified during initialisation and simulation: {} and {}'.format(params_dict['initialisation']['force_field'], params_dict['simulation']['force_field']))

    #Extract general Parameters
    working_dir_name = params_dict['general']['working_dir_name']   
    initial_iteration = params_dict['general']['initial_iteration'] 
    max_iterations = params_dict['general']['max_iterations'] 
    iter_add_chain = params_dict['general']['iter_add_chain']
    n_add_chain = params_dict['general']['n_add_chain']
    mapping = params_dict['general']['mapping']
    n_final_potentials = params_dict['general']['n_final_potentials']
    random_state = params_dict['general']['random_state']
    
    gpaw = params_dict['general']['gpaw']
    perform_volume_scan = params_dict['general']['perform_volume_scan']

    sim_dict_al = params_dict['simulation']
    sim_dict_default = params_dict['initialisation']
    force_field = sim_dict_default['force_field']

    if mapping == None:
        ff_file = params_dict['general']['force_field_file']
        rules_file = params_dict['general']['atom_type_rules']
        info_dict = generate_molecule_topology(smiles=sim_dict_default['smiles'], topology_type=force_field, 
                                                ff_file=ff_file, rules_file=rules_file, use_random_coords=True,
                                                random_state=random_state)
        atom_type_to_element = info_dict['atom_type_to_element']
        mapp = ''
        for k in atom_type_to_element.keys():
            mapp += '{} '.format(atom_type_to_element[k])
        params_dict['general']['mapping'] = mapp
        mapping = mapp

    #Define atom type mapping
    atom_types = [m for m in mapping.replace(' ' ,'')]

    if params_dict['pace']['particles'] == None:
        params_dict['pace']['particles'] = list(np.unique(np.array(atom_types)))

    #Always remember the main path
    main_path = os.getcwd()

    print('Input', flush=True)
    print('=====', flush=True)
    print(params_dict, flush=True)
    print('Start Active Learning', flush=True)
    print('=====================', flush=True)
    print('Main path: {}'.format(main_path), flush=True)
    if gpaw:
        print('Using GPAW for Reference calculations', flush=True)
    else:
        print('Using LAMMPS for Reference calculations', flush=True)

    if sim_dict_al['dispersion_corr'] != sim_dict_default['dispersion_corr']:
        raise Exception('Dispersion correction must be used either for all or for no simulations')
    else:
        print('Dispersion correction in MD simulations: {}'.format(sim_dict_al['dispersion_corr']), flush=True)

    if perform_volume_scan:
        vol_scan_mode = params_dict['volume_scan']['volume_scan_mode']
        vol_scan_steps = params_dict['volume_scan']['volume_scan_steps']
        vol_scan_struct = params_dict['volume_scan']['n_structures']
        print('Performing volume scans in {} mode'.format(vol_scan_mode), flush=True)
        if vol_scan_mode == 'interval':
            print('Perform volume scan every {} steps using {} structures'.format(vol_scan_steps, vol_scan_struct), flush=True)
        elif vol_scan_mode == 'steps':
            print('Perform volume scan for step(s) {} using {} structures'.format(vol_scan_steps, vol_scan_struct), flush=True)

    print("Using following atom type mapping: {}".format(atom_types), flush=True)
    print('')

    #Use random generator
    if random_state == -1:
        rng = np.random.default_rng(None)
    else:
        rng = np.random.default_rng(random_state)
    
    seed_history = []
    
    ###################################################################################
    #Run Active Learning
    #Do not change here
    ##################################################################################

    os.chdir(main_path)
    working_dir = os.path.join(main_path, working_dir_name)

    #
    addition_step = 0

    #Iterate 
    for i in range(initial_iteration,max_iterations,1):
        print('Working on iteration {}...'.format(i), flush=True)
        iteration_dir = os.path.join(working_dir, 'iter_{}'.format(i))
    
        if i==0: #Initialization
            skip_fitting = False
            data = initialization(iteration_dir, atom_types, params_dict)   
        
        else: #Referece simulations for extrapolated structures
            print('Working on reference simulations...', flush=True)

            pot_iter = 0
            print('Read data from last iteration', flush=True)
            for j in range(i):
                try:
                    potential_path = os.path.join(working_dir, 'iter_{}'.format(j), 'potential')
                    data_old = pd.read_pickle(os.path.join(potential_path, 'my_data_sim.pckl.gzip'), compression='gzip')
                    pot_iter = j
                    print('Potential from iteration {} found'.format(j))
                except:
                    print('Potential from iteration {} not found'.format(j))
            print('Using potential from iteration {}'.format(pot_iter))

            sim_path = os.path.join(working_dir, 'iter_{}'.format(i-1), 'simulation')
            print('Done', flush=True)

            #Check for existence of extrapolated structures
            data_new, skip_fitting = check_extrapolated_structures(sim_path, addition_step, n_add_chain)

            data_collected = pd.DataFrame()  
            if skip_fitting == None:
                break            

            elif skip_fitting == True: #Add more chains if no extrapolated structures are found
                sim_dict_al['n_mols'] = n_add_chain[addition_step]
                addition_step += 1
                    
                
            else: #Perform reference calculations
                #Volume scan
                if perform_volume_scan and i != 0:
                    if sim_dict_al['n_mols'] < 2:
                        print('Skipping volume scans for less than 2 molecules', flush=True)
                    else:
                        if vol_scan_mode == 'interval':
                            if vol_scan_steps == -1:
                                print('Performing volume scan', flush=True)
                                data_scan = create_volume_scan_data(data_new, params_dict)
                                data_new = pd.concat([data_new, data_scan])
                            else:
                                if i % vol_scan_steps == 0:
                                    print('Performing volume scan', flush=True)
                                    data_scan = create_volume_scan_data(data_new, params_dict)
                                    data_new = pd.concat([data_new, data_scan])
                        elif vol_scan_mode == 'steps':
                            if i in vol_scan_steps:
                                print('Performing volume scan', flush=True)
                                data_scan = create_volume_scan_data(data_new, params_dict)
                                data_new = pd.concat([data_new, data_scan])
                        elif vol_scan_mode == 'final':
                            continue
                        else:
                            raise Exception('Volume scan mode not implemented')
                
                if gpaw:
                    perform_gpaw_reference_calculations(iteration_dir, data_new, params_dict)
                    data_collected = collect_gpaw_reference_calulations(iteration_dir, data_new, params_dict)
                else:
                    except_list = perform_lammps_reference_calculations(iteration_dir, data_new, info_dict='infer', params_dict=params_dict)
                    data_collected = collect_lammps_reference_calculations(iteration_dir, data_new, params_dict, except_list)
            
            data = unite_data(data_old, data_collected, params_dict)
                
        #If more chains are added earlier, the fitting of the potential can be skipped
        if not skip_fitting:    
            fit_potential(i, iteration_dir, data, params_dict)
            #Fit several final potentials to see which predicts inter vs. intra molecular interactions best
            if i==max_iterations-1:
                for fp in range(1, n_final_potentials):
                    fit_potential(i, iteration_dir, data, params_dict, appendix='_{}'.format(fp), random_state_mod=fp*42)

        #Add more chains to test simulation box
        for k, n_iter in enumerate(iter_add_chain):
            if i == n_iter:
                print('Number of chains in test simulation changed to {}'.format(n_add_chain[k]), flush=True)
                sim_dict_al['n_mols'] = n_add_chain[k]
                addition_step +=1

        seeds = perform_test_simulations(i, working_dir, iteration_dir, skip_fitting, rng, sim_dict_al, params_dict)
        seed_history.append(seeds)

        collect_test_simulations(iteration_dir, params_dict)
        print('#############################################################', flush=True)

    if vol_scan_mode == 'final':
        print('Performing final volume scans')
        iteration_dir = os.path.join(working_dir, 'iter_{}_final_vol_scan'.format(max_iterations))
        print('Read data from last iteration', flush=True)
        for j in range(max_iterations):
            try:
                potential_path = os.path.join(working_dir, 'iter_{}'.format(j), 'potential')
                data_old = pd.read_pickle(os.path.join(potential_path, 'my_data_sim.pckl.gzip'), compression='gzip')
                pot_iter = j
                print('Potential from iteration {} found'.format(j))
            except:
                print('Potential from iteration {} not found'.format(j))
        print('Using potential from iteration {}'.format(pot_iter))
        
        data_scan = create_volume_scan_data(data_old, params_dict)
        if gpaw:
                perform_gpaw_reference_calculations(iteration_dir, data_scan, params_dict)
                data_collected = collect_gpaw_reference_calulations(iteration_dir, data_scan, params_dict)
        else:
            except_list = perform_lammps_reference_calculations(iteration_dir, data_scan, info_dict='infer', params_dict=params_dict)
            data_collected = collect_lammps_reference_calculations(iteration_dir, data_scan, params_dict, except_list)
        data = unite_data(data_old, data_collected, params_dict)
        fit_potential(max_iterations, iteration_dir, data, params_dict)
        seeds = perform_test_simulations(max_iterations, working_dir, iteration_dir, False, rng, sim_dict_al, params_dict)
        seed_history.append(seeds)
        collect_test_simulations(iteration_dir, params_dict)
        
        
    print('Active Learning has finished!', flush=True)
