"""
GPAW input file.

Needs to be modified to change GPAW settings.
"""

import os
import pandas as pd
import numpy as np

from gpaw import GPAW, PW, MethfesselPaxton
from copy import deepcopy
from ase.calculators.dftd3 import DFTD3

import argparse


__path__ = os.getcwd()

parser=argparse.ArgumentParser()
parser.add_argument('--path', '-p', type=str, help='path', default='.')
parser.add_argument('--ecut', '-e', type=float, help='Energy cutoff', default=800)
parser.add_argument('--kpoints', '-k', type=int, help='Kpoints', default=1)
parser.add_argument('--functional', '-f', type=str, help='Functional', default='PBE')
parser.add_argument('--d3corr', '-d', type=bool, help='D3 correction', default=True)

args = parser.parse_args()
path = args.path
kpoints = args.kpoints
energy_cutoff = args.ecut
xc_functional = args.functional
d3_corr = args.d3corr


kpts = (kpoints, kpoints, kpoints)

print('Start GPAW calculations')
df = pd.read_pickle(os.path.join(path, 'initial_structures.pckl.gzip'), compression='gzip')
df_calc = df.copy()
indices = list(df_calc.index)

for i in range(len(df)):
    structure = deepcopy(df['ase_atoms'].iloc[i])
    if d3_corr:
        dft = GPAW(mode=PW(energy_cutoff), txt='structure_{}.txt'.format(i), xc=xc_functional,
                   occupations=MethfesselPaxton(width=float(0.1)), kpts=kpts)
        calc = DFTD3(dft=dft, xc=xc_functional.lower(), damping='bj')
    else:
        calc = GPAW(mode=PW(energy_cutoff), txt='structure_{}.txt'.format(i), xc='PBE', occupations=MethfesselPaxton(width=float(0.1)), kpts=kpts)

    structure.calc = calc
    forces = structure.get_forces()
    pot_energy = structure.get_potential_energy()
    df_calc.at[indices[i], 'energy'] = float(pot_energy)
    df_calc.at[indices[i], 'energy_corrected'] = float(pot_energy)
    df_calc.at[indices[i], 'forces'] = np.array(forces)

    df_calc.to_pickle('structure_{}.pckl.gzip'.format(i),
                  compression='gzip',
                  protocol=4)
