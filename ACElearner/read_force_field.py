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

def load_default_data(default_type):
    package_dir = os.path.dirname(os.path.abspath(__file__))
    if default_type=='all-atoms':
        defaults_path = os.path.join(package_dir, 'templates', 'ff_all_atoms.yaml')
    elif default_type=='united-atoms':
        defaults_path = os.path.join(package_dir, 'templates', 'ff_united_atoms.yaml')
    else:
        raise Exception("Default atom type not implemented: {}; Chose one of 'all-atoms', 'united-atoms'".format(default_type))
    data = load_yaml_config(defaults_path)
    return data

def get_atom_type_dict(data_path=None, default_type='all-atoms'):
    """ Load atom types """
    if data_path == None:
        data = load_default_data(default_type)
    else:
        data = load_yaml_config(data_path)
    return data['atom_types']

def get_bond_type_dict(data_path=None, default_type='all-atoms'):
    """ Load bond types """
    if data_path == None:
        data = load_default_data(default_type)
    else:
        data = load_yaml_config(data_path)
    return data['bond_types']

def get_angle_type_dict(data_path=None, default_type='all-atoms'):
    """ Load angle types """
    if data_path == None:
        data = load_default_data(default_type)
    else:
        data = load_yaml_config(data_path)
    return data['angle_types']

def get_dihedral_type_dict(data_path=None, default_type='all-atoms'):
    """ Load dihedral types """
    if data_path == None:
        data = load_default_data(default_type)
    else:
        data = load_yaml_config(data_path)
    return data['dihedral_types']

def extract_dihedral_types(dihedral_type_dict):

    mapped_dict = {}
    for k1 in dihedral_type_dict['params'].keys():
        for k2 in dihedral_type_dict['params'][k1].keys():
            for k3 in dihedral_type_dict['params'][k1][k2].keys():
                for k4 in dihedral_type_dict['params'][k1][k2][k3].keys():
                    d = dihedral_type_dict['params'][k1][k2][k3][k4]
                    keys = dihedral_type_dict['params'][k1][k2][k3][k4].keys()
                    lkeys = len(keys)-1
                    ddict = {}
                    for i in range(lkeys):
                        if dihedral_type_dict['style'] == 'nharmonic':
                            idx_c = 'c{}'.format(i)
                        elif dihedral_type_dict['style'] == 'fourier':
                            idx_c = 'c{}'.format(i+1)
                        else:
                            raise Exception('Dihedral style not implemented')
                        ddict[idx_c] = d[idx_c]
                    mapped_dict[d['id']] = ddict
    
    return mapped_dict

def extract_angle_types(angle_type_dict):

    mapped_dict = {}
    for k1 in angle_type_dict['params'].keys():
        for k2 in angle_type_dict['params'][k1].keys():
            for k3 in angle_type_dict['params'][k1][k2].keys():
                d = angle_type_dict['params'][k1][k2][k3]
                mapped_dict[d['id']] = {'a': d['a'], 'k': d['k']}
    
    return mapped_dict

def extract_bond_types(bond_type_dict):

    mapped_dict = {}
    for k1 in bond_type_dict['params'].keys():
        for k2 in bond_type_dict['params'][k1].keys():
            d = bond_type_dict['params'][k1][k2]
            mapped_dict[d['id']] = {'d': d['d'], 'k': d['k']}
    
    return mapped_dict