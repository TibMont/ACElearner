import os
import shutil

def write_pacemaker_input(file, settings_dict=None, mode='continue'):
    keys = ['name', 'particles', 'radbase', 'cut_off', 'rcut', 'nradmax_by_orders', 'lmax_by_orders', 'kappa', 'L1', 'L2', 'r_in', 'delta_in', 'initial_potential', 'fs_parameters', 'ndensity', 'seed', 'fit_cycles', 'ladder_step', 'ladder_type', 'test_size', 'weighting_policy', 'max_iter', 'max_functions']
    def_values = ['', ['H'], 'SBessel', 3.0, 3.0, [100], [0], [0.99], 0, 1e-8, 0.8, 0.5, None, [1,1], 1, 42, 1, 100, 'body_order', 0.05, 'EnergyBasedWeightingPolicy', 1000, 700]
    if settings_dict == None:
        settings_dict = {}

    for k, v in zip(keys, def_values):
        if k not in settings_dict.keys():
            settings_dict[k] = v

    fit_input_yaml = open(file, 'w')
    input_string = None

    ##############################################
    #Potential block                             #
    ##############################################
    
    if settings_dict['initial_potential'] == None:
        potential_block = """
#################################################################
## Potential definition section
#################################################################
potential:
  deltaSplineBins: 0.001
  elements: """+str(settings_dict['particles'])+"""
  embeddings:
    ALL: {
      npot: 'FinnisSinclairShiftedScaled',
      fs_parameters: """+str(settings_dict['fs_parameters'])+""",
      ndensity: """+str(settings_dict['ndensity'])+""",
    }

  bonds:
     ALL: {
      radbase: """+str(settings_dict['radbase'])+""",
      radparameters: [ 5.25 ],
      rcut: """+str(settings_dict['rcut'])+""",
      dcut: 0.01, 

      r_in: """+str(settings_dict['r_in'])+""",
      delta_in: """+str(settings_dict['delta_in'])+""",

      NameOfCutoffFunction: cos,
    }

  functions:  
    number_of_functions_per_element: """+str(settings_dict['max_functions'])+"""
    ALL: {
            nradmax_by_orders: """+str(settings_dict['nradmax_by_orders'])+""",
            lmax_by_orders: """+str(settings_dict['lmax_by_orders'])+"""
        }
"""
    elif mode == 'continue':
        potential_block = """
#################################################################
## Potential definition section
#################################################################
potential: 
  filename: """+str(settings_dict['initial_potential'])+"""
"""
    elif mode == 'ladder':
        potential_block = """
        #################################################################
## Potential definition section
#################################################################
potential:
  initial_potential: """+str(settings_dict['initial_potential'])+"""
  deltaSplineBins: 0.001
  elements: """+str(settings_dict['particles'])+"""
  embeddings:
    ALL: {
      npot: 'FinnisSinclairShiftedScaled',
      fs_parameters: [ 1, 1],
      ndensity: 1,
    }

  bonds:
     ALL: {
      radbase: """+str(settings_dict['radbase'])+""",
      radparameters: [ 5.25 ],
      rcut: """+str(settings_dict['rcut'])+""",
      dcut: 0.01, 

      r_in: """+str(settings_dict['r_in'])+""",
      delta_in: """+str(settings_dict['delta_in'])+""",

      NameOfCutoffFunction: cos,
    }

  functions:  

    ALL: {
            nradmax_by_orders: """+str(settings_dict['nradmax_by_orders'])+""",
            lmax_by_orders: """+str(settings_dict['lmax_by_orders'])+"""
        }
"""

    ##############################################
    #Fit block                                   #
    ##############################################

    if mode == 'ladder':
        fit_block = """
#################################################################
## Fit specification section
#################################################################
fit:
  loss: { kappa: """+str(settings_dict['kappa'])+""", L1_coeffs: """+str(settings_dict['L1'])+""",  L2_coeffs: """+str(settings_dict['L2'])+"""}
  # if kappa: auto, then it will be determined from the variation of energy per atom and forces norms in train set

  optimizer: BFGS # or L-BFGS-B
  
  fit_cycles: """+str(settings_dict['fit_cycles'])+"""

  ## maximum number of minimize iterations
  maxiter: 1000

  ## additional options for scipy.minimize
  #  options: {maxcor: 100}

  ## Automatically find the smallest interatomic distance in dataset  and set inner cutoff based on this
  #  repulsion: auto

  ladder_step: """+str(settings_dict['ladder_step'])+"""
  ladder_type: """+str(settings_dict['ladder_type'])+"""
"""
    else: 
        fit_block = """
#################################################################
## Fit specification section
#################################################################
fit:
  loss: { kappa: """+str(settings_dict['kappa'])+""", L1_coeffs: """+str(settings_dict['L1'])+""",  L2_coeffs: """+str(settings_dict['L2'])+"""}
  # if kappa: auto, then it will be determined from the variation of energy per atom and forces norms in train set

  optimizer: BFGS # or L-BFGS-B
  
  fit_cycles: """+str(settings_dict['fit_cycles'])+"""

  ## maximum number of minimize iterations
  maxiter: """+str(settings_dict['max_iter'])+"""

  ## additional options for scipy.minimize
  #  options: {maxcor: 100}

  ## Automatically find the smallest interatomic distance in dataset  and set inner cutoff based on this
  #  repulsion: auto

  #ladder_step: 100
  #ladder_type: power_order
"""

    if settings_dict['test_set_name'] == None:
        test_block = """
#####################################################
############
## Dataset specification section
#################################################################
data:
  filename: my_data_"""+str(settings_dict['name'])+""".pckl.gzip       # force to read reference pickled dataframe from given file
  test_size: """+str(settings_dict['test_size'])+"""

"""
    else:
        test_block = """
#####################################################
############
## Dataset specification section
#################################################################
data:
  filename: my_data_"""+str(settings_dict['name'])+""".pckl.gzip       # force to read reference pickled dataframe from given file
  test_filename: """+str(settings_dict['test_set_name'])+"""

"""
        
    ##############################################
    #Other Input                                 #
    ##############################################

    
    input_string = """cutoff: """+str(settings_dict['cut_off'])+""" # cutoff for neighbour list construction
seed: """+str(settings_dict['seed'])+"""  # random seed


#################################################################
## Metadata section
#################################################################
metadata:
  origin: "Automatically generated input"

"""+potential_block+test_block+fit_block+"""
#################################################################
#Data weighting specification
#################################################################
weighting: {
    type: """+str(settings_dict['weighting_policy'])+""",
    ## number of structures to randomly select from the initial dataset
    nfit: 10000,
    ## only the structures with energy up to E_min + DEup will be selected
    DEup: 2.0,  ## eV, upper energy range (E_min + DElow, E_min + DEup)        
    ## only the structures with maximal force on atom  up to DFup will be selected
    DFup: 4.0, ## eV/A
    ## lower energy range (E_min, E_min + DElow)
    DElow: 0.6,  ## eV
    ## delta_E  shift for weights, see paper
    #DE: 1.0,
    ## delta_F  shift for weights, see paper
    #DF: 1.0,
    ## 0<wlow<1 or None: if provided, the renormalization weights of the structures on lower energy range (see DElow)
    #wlow: 0.75,
    ##  "convex_hull" or "cohesive" : method to compute the E_min
    #energy: convex_hull,
    ## structures types: all (default), bulk or cluster
    #reftype: all,
    ## random number seed
    #seed: 42
}

#################################################################
## Backend specification section
#################################################################
backend:
  evaluator: tensorpot
  batch_size: 100
  display_step: 50
"""
    fit_input_yaml.write(input_string)
    fit_input_yaml.close()
    

def start_job(input_yaml, name, slurm_config):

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
