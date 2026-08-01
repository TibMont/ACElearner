import numpy as np
import pandas as pd

from scipy.optimize import curve_fit

#Written by ChatGPT, modified
def add_density_column(df, n_molecules, molecular_weight):
    """
    Adds a 'Density' column to a thermo DataFrame.

    Parameters:
        df (pd.DataFrame): A LAMMPS thermo DataFrame containing 'Volume' column.
        n_molecules (int): Number of molecules in the simulation.
        molecular_weight (float): Molecular weight in g/mol.

    Returns:
        pd.DataFrame: Modified DataFrame with 'Density' column in g/cm^3.
    """
    if 'Volume' not in df.columns:
        raise ValueError("DataFrame must contain 'Volume' column.")

    volume_cm3 = df['Volume'] * 1e-24  # convert from Å^3 to cm^3
    total_mass_g = n_molecules * molecular_weight / 6.022e23  # total mass in grams

    df = df.copy()
    df['Density'] = total_mass_g / volume_cm3  # g/cm^3

    return df

def col2arr(data):
    data_arr = []
    for i in range(len(data)):
        data_arr.append(data.iloc[i])

    return np.array(data_arr)

def get_center(bins):
    return bins[:-1] + (bins[1]-bins[0])/2

def gaussian(x, A, mu, sigma):
    return A * np.exp(-((x - mu)**2) / (2 * sigma**2))

#Written by ChatGPT
def fit_gaussian(x_data, y_data, initial_guess='auto', **kwargs):
    # Initial guess: amplitude, mean, std dev
    if initial_guess == 'auto':
        initial_guess = [np.max(y_data), np.mean(x_data), np.std(x_data)]
    
    # Fit the data
    popt, pcov = curve_fit(gaussian, x_data, y_data, p0=initial_guess, **kwargs)
    
    return popt  # returns [A, mu, sigma]