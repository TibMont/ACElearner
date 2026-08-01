ACElearner
==========

ACElearner is a small package to automatize Active Learning of ACE potentials using pacemaker and Lammps (and optionally GPAW). It is designed to use within HPC environments. Make sure that the Slurm workload manager is available on your system. 

The idea of ACElearner is to quickly test which settings are useful for Active Learning of ACE potentials for molecules, in particular polymers, and fastly obtain a large number of reference structures using cheap MD-reference simulations. Once a good set of reference structures is obtained, it is easily possible to recalculate energies and forces with the DFT-code of your choice and obtain a QM-accurate potential. 
Alternatively, the reference structures can be directly evaluated using the GPAW DFT-code.

This tool is essentially powerful to fit potentials for systems of one single kind of molecule. It should be also possible to use the tool for systems consisting of more than one kind of molecules. However this probably requires adjustments of the code. 

Usage
-----

To use ACElearner, you need to define all input parameters in a yaml file. An example yaml file is given within this package. For parameters that are not given within this yaml file, default values are assumed.
Settings for force field and automatic molecule topology detection can be configured using further yaml files. Slurm settings can also be configured via an additional yaml file.
To start the automatized active learning loop, you just need to put the following lines in your python script:

```python
from ACElearner.run import run_active_learning
run_active_learning('example.yaml')
```

During Active Learning, ACElearner does the following steps automatically:

1. Create a 3D structure of the molecule under consideration from a SMILES string using RDKit
2. Perform an initial simulation using LAMMPS for either a single and/or clusters of this molecule
3. Use structures generated during the initial simulation to train an initial ACE potential
4. Run one or more test simulations with the ACE potential
5. Extract structures from test simulations for which ACE needs to extrapolate more than a given theshold
6. Add a subset of the extrapolated structures to the training set
7. Optional: For the subset perform volume scans and add the new structures to the training set too 
8. Retrain the potential (using either cheap MD or accurate GPAW calculations)
9. Repeat steps 4 to 8

If no extrapolated structures are found within all test simulations, the Active Learning either stops or more molecules are added automatically to the simulation box.


Installation
------------

Before installing ACElearner, you need to install pacemaker and a version of Lammps that supports ACE potentials. 
The code is tested with Lammps 2024 (Update 1), and ML-PACE, MANYBODY, KSPACE, MOLECULE, EXTRA-MOLECULE, OPEN-MP and EXTRA-DUMP packages. Optionally, to utilize GPUs also KOKKOS can be installed. In this case make sure to use the correct setup for your CPU and GPU architecture. 
If you would like to use GPAW for accurate DFT calculations, you also need to install the GPAW library. 
The code is tested with GPAW 25.7.0 and LIBXC 7.0

Furthermore, the package is designed for running the calculations on a HPC-cluster using slurm for job distribution. Make sure you have slurm installed on your system.

The package itself can be installed via the following command:

    pip install git+https://github.com/TibMont/ACElearner.git

Reference force field
---------------------

Currently, linear alkane chains and branched isomers are supported by default, using the OPLS-AA parameters. Furthermore, there is limited support for glyme and PEO like molecules.
Further parameters can be included by adding them to the data.py file.

Features
--------
- Simple input via yaml-file
- Automatic structure setup from SMILES strings
- Chose between Lammps and GPAW for reference calculations
- Automatic potential fitting
- Automatic test simulations in Lammps
- Volume scans for extrapolative structures
- Final volume scans for a random selection from all structures

