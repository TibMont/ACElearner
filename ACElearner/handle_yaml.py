import os
import yaml

def load_yaml_config(file_path):
    """Load configuration from a YAML file."""
    try:
        with open(file_path, 'r') as file:
            return yaml.safe_load(file)
    except FileNotFoundError:
        print(f"Error: Configuration file '{file_path}' not found")
        return {}
    except yaml.YAMLError as e:
        print(f"Error parsing YAML file: {str(e)}")
        return {}

def merge_with_defaults(config_data, default_values):
    """
    Merge configuration data with default values recursively.
    
    Parameters:
    -----------
    config_data : dict
        Current configuration data
    default_values : dict
        Default values dictionary
    
    Returns:
    --------
        dict: Updated configuration with all required keys
    """
    merged_config = config_data.copy()
    
    for key, default_value in default_values.items():
        if isinstance(default_value, dict):
            if key not in merged_config:
                merged_config[key] = {}
            merged_config[key] = merge_with_defaults(
                merged_config[key],
                default_value
            )
        else:
            if key not in merged_config:
                merged_config[key] = default_value
    return merged_config

def replace_none(data):
    """ Replace 'None' in a dictionary by None """
    for k1 in data.keys():
        for k2 in data[k1].keys():
            if data[k1][k2] == 'None':
                data[k1][k2] = None
    return data

def create_absolute_paths(params_dict):
    keys = ['lammps', 'force_field_file', 'atom_type_rules', 'slurm_config']
    cwd = os.getcwd()

    for key in keys:
        val = params_dict['general'][key]
        if val != None and val != 'None' and not val.startswith("/"):
            params_dict['general'][key] = os.path.join(cwd, val)

    return params_dict
    