import os
import shutil

def create_dir(name, overwrite = False, verbose=False, raise_error=True):
    path = name
    ok = False
    if os.path.isdir(path):
        if overwrite == True:
            if verbose:
                print('Overwrite directory: {}'.format(path))
            shutil.rmtree(path)
            os.makedirs(path)
            ok = True
        else:
            if raise_error:
                raise Exception('Directory already exists. Be careful with overwriting. Set overwrite = True or chose another name.') 
            else: 
                return False
    else: 
        os.makedirs(path)
        ok = True
        if verbose:
            print('New directory created: {}'.format(path))
    return ok