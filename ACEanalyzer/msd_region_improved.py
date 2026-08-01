import MDAnalysis as mda
from copy import deepcopy
import numpy as np
import numba
from scipy.spatial import distance_matrix
import matplotlib.pyplot as plt
from collections import defaultdict, deque

import numba as nb
import numpy as np
from numba.types import float64, int64

from MDAnalysis.analysis import distances

from tqdm.notebook import tqdm
import copy
import time as ttt

from ACEanalyzer.msd import get_real_coords, shift_com, com, make_molecules_whole_numba

from ACEanalyzer.selection import select_chain_region

def unwrap_frame(positions, old_pos, bond_list, dimensions):
    pos = positions.copy()
    pos = make_molecules_whole_numba(pos, bond_list, dimensions[:3])
    pos = get_real_coords(dimensions[:3], pos, old_pos)
    old_pos = copy.deepcopy(pos)
    com_pos = com(pos)
    pos = shift_com(pos, com_pos)
    return pos, old_pos

#calc position of molecules from their atoms positions
def calc_mol_positions(ion):
    x = np.array([res.atoms.center_of_mass() for res in ion.residues], 
                 dtype=np.float32)
    return x

def logfile(message, logfile='msd.log', mode='a'):
    with open(logfile, mode) as file:
        file.write(message+'\n')

def process_trajectory(traj, each=1000, log_name='msd.log', max_frames=-1, VERBOSE=True):
    """
    Process a trajectory with:
    - index-based downsampling (each)
    - overlap removal (non-monotonic time)
    - approximate constant time spacing

    Parameters
    ----------
    traj : iterable
        Lammps trajectory file (.lammpstrj) which contains a time attribute
    each : int
        index stride for downsampling
    max_frames: int
        maximum number of frames to collect

    Returns
    -------
    dict 
    """

    unique_frames = 0
    duplicate_frames = 0
    spacing_frames = 0

    # initial reference
    last_taken_time = traj[0].time

    # estimate base timestep from downsampled stride
    base_dt = traj[min(each, len(traj) - 1)].time - traj[0].time

    selected_times = []
    selected_frames = []

    #Initial frame
    unique_frames += 1
    selected_times.append(last_taken_time)
    selected_frames.append(0)
    
    i = each

    if len(traj) > 1000:
        print_per = 100
    elif len(traj) > 100:
        print_per = 10
    else:
        print_per = 1

    print_counter = 0
    while i < len(traj):
        if VERBOSE == True and print_counter == print_per:
            logfile('      ...frame {} from {}'.format(i, len(traj)), log_name)
            print_counter = 0

        ts = traj[i]
        t = ts.time
        print_counter +=1

        # --- overlap detection ---
        if t < last_taken_time:
            duplicate_frames += 1
            i += each
            continue

        # --- spacing constraint ---
        if t - last_taken_time < base_dt:
            spacing_frames += 1
            i += 1
            continue

        # --- accept frame ---
        unique_frames += 1
        last_taken_time = t
        selected_times.append(t)
        selected_frames.append(i)
        
        i += each
        if max_frames > 0 and len(selected_times)>=max_frames:
            break

    return {
        "total_frames": len(traj),
        "unique_frames": unique_frames,
        "duplicate_frames": duplicate_frames,
        "spacing_frames": spacing_frames,
        "times": np.array(selected_times),
        "frames": np.array(selected_frames),
        "base_dt": base_dt,
    }

#calculate the msd in any spatial direction and write it to an output file
def write_msd(numframes, lagtimes, sel, timestep, x, OUTFILE, resnr, 
              single_time, each):
    """
    This function calculates the MSD from given positions of atoms and prints 
    the MSD to an output file.

    Parameters
    ----------
    numframes : int
        number of the frames to be analysed.
    lagtimes : np.array
        array, that contains information for which times msd should be 
        calculated, e.g. use np.logspace(...).
    sel : MDanalysis selection of atoms
        Selection of the atoms as made in MDanalysis.
    timestep : double
        timestep in ps.
    x : np.array
        Contains the positions of the atoms, 
        shape=[numframes,number of atoms, 3].
    OUTFILE : str
        Name of the output file.
    resnr : bool
        Calculation for atoms or molecules, use False for atoms and True for 
        molecules.
    single_time : int
        number of the part of the trajectory that is analysed.

    Returns
    -------
    None.

    """
    path = ''
    #path=''
    times = []
    msd = []
    msdx = []
    msdy = []
    msdz = []
    
    for lag in lagtimes:
        
        m = 0.0
        mx = 0.0
        my = 0.0
        mz = 0.0

        for i in range( int(numframes/each) - lag ): 
            d = x[i+lag] - x[i]
            dx = x[i+lag][:, 0]-x[i][:, 0]
            dy = x[i+lag][:, 1]-x[i][:, 1]
            dz = x[i+lag][:, 2]-x[i][:, 2]
            
            m += np.mean(np.sum( d * d, axis=1))
            mx += np.mean(dx * dx)
            my += np.mean(dy * dy)
            mz += np.mean(dz * dz)
            
        m /= ( int(numframes/each) - lag )
        mx /= ( int(numframes/each) - lag )
        my /= ( int(numframes/each) - lag )
        mz /= ( int(numframes/each) - lag )

        times.append( lag * timestep * each)
        msd.append( m )
        msdx.append( mx )
        msdy.append( my )
        msdz.append( mz )

    with open(path+str(single_time)+"_"+OUTFILE, 'w') as output:
        for t, ms, mx, my, mz in zip(times, msd, msdx, msdy, msdz ):
            output.write("{t:12.3f} \t {ms:8.3f} \t {mx:8.3f} \t {my:8.3f} \t {mz:8.3f} \n".format(**vars()))

def calc_msd(DATAFILE, DUMPFILE, ATOM=[], ATOMOUT=[], MOL=[], MOLOUT=[], 
             fractions = [0.5], regions = ['full'], group_by = 'residue',
             NDATA=100, TIMEFACTOR=1, CYCLES=1, dt=1, each=1, VERBOSE=False, log_name='msd.log'):

    """A method to calculate the mean squared displacement (MSD) from a LAMMPS data and trajectory file.
    Multiple continuous, non-overlapping trajectory files can be used.
    
    Parameters
    ----------
    DATAFILE : .data file
        The file containing the structure and topology.
    DUMPFILE : .tpr file
        The .lammpstrj file containing the trajectory.
    ATOM : list, default = []
        List of strings that contains information for which single atoms the 
        MSD should be calculated. 
        The input strings are used as in MDanalysis.
    ATOMOUT : list, default = []
        List of strings that contains the name of the outputfiles 
        corresponding to ATOM.
    MOL : list, default = []
        List of strings that contains information for which molecules or part 
        of molecules the MSD should be calculated. 
        The input strings are used as in MDanalysis.
    MOLOUT : list, default = []
        List of strings that contains the name of the outputfiles 
        corresponding to MOL.
    NDATA : int, default = 100
        Number of data points for MSD calculation.
    TIMEFACTOR : double, default = 1
        Number between 0 and 1 that defines how much of the trajectory should 
        be used for MSD calculation.
    CYCLES : int, default = 1
        The number of parts in which the trajectory should be splitted. The 
        MSDs are calculated for each part individually.
    dt : float, default = 1
        Timestep, can not be inferred from Lammps data file.
    each : int, default = 1
        Can be used to skip frames.
    VERBOSE : bool, default = False
        Switch output of calculation on and off
        
    Returns
    -------
    None.
    
    """

    logfile('MSD Calculation', log_name, mode='w')
    logfile('===============')
    logfile('Author: Mirko Fischer', log_name)
    logfile('Version: 0.0.1', log_name)
    logfile('')
        
    starttime = ttt.time()
    logfile('computing MSD from {}, {}'.format(DATAFILE, DUMPFILE), log_name)
    
    #u = mda.Universe(datafile, topology_format='DATA')
    logfile('-> creating universe ...', log_name)
    universe = mda.Universe(DATAFILE, DUMPFILE, topology_format='DATA', format="LAMMPSDUMP", dt=dt)
    universe_time = ttt.time()
    logfile('   ... done', log_name)
    
    logfile('-> selecting atoms ...', log_name)
    #setup of general parameters

    selatom = []
    selmol = []

    ATOMOUT_NAME = copy.copy(ATOMOUT)
    MOLOUT_NAME = copy.copy(MOLOUT)

    ATOMOUT = []
    MOLOUT = []

    for region in regions:
        if region == 'full':
            for a, out in zip(ATOM, ATOMOUT_NAME):
                selection = universe.select_atoms(a)
                selatom.append(selection)
                ATOMOUT.append(f'reg_{region}_{out}')
            for m, out in zip(MOL, MOLOUT_NAME):
                selection = universe.select_atoms(m)
                selmol.append(selection)
                MOLOUT.append(f'reg_{region}_{out}')
        else:
            for fraction in fractions:
                for a, out in zip(ATOM, ATOMOUT_NAME):
                    selection = select_chain_region(universe, a, fraction=fraction, region=region, group_by=group_by)
                    selatom.append(selection)
                    ATOMOUT.append(f'reg_{region}_frac_{fraction}_{out}')
                
                for m, out in zip(MOL, MOLOUT_NAME):
                    selection = select_chain_region(universe, m, fraction=fraction, region=region, group_by=group_by)
                    selmol.append(selection)
                    MOLOUT.append(f'reg_{region}_frac_{fraction}_{out}')
    
    #specify which molecules should be unwraped
    wrap_atoms =universe.select_atoms('all') 
    wrap_bonds = wrap_atoms.bonds
    bond_list = []
    for b in wrap_bonds:
        bond = b.atoms.ids
        bond_list.append(bond)
    bond_list = np.array(bond_list)-1
    
    allatoms = universe.select_atoms("all")
    selection_time = ttt.time()
    logfile('   ... done', log_name)

    logfile('-> computing MSD ...', log_name) 
    numframes = int(len(universe.trajectory)*TIMEFACTOR)
    timestep = universe.trajectory.dt
    
    #initialize first timestep
    t = 0
    ts = universe.trajectory[0]
    pos, oldpos = unwrap_frame(ts.positions, ts.positions, bond_list, ts.dimensions)
    initialization_time = ttt.time()

    print_prop = int(numframes/CYCLES/each/100)
    if print_prop == 0:
        print_prop = 1
    
    #do the calculations for each part of the trajectory
    cycle_msd_times = np.zeros((CYCLES, 3))
    for single_time in range(CYCLES):
        cycle_msd_times[single_time, 0] = ttt.time()
        logfile('   -> Working on Part {}/{}'.format(single_time+1, CYCLES), log_name)
        logfile('      -> Preparing trajectory', log_name)
        #setup individual parameters for each part of the trajectory
        lagtimes = np.logspace(0, (np.log10(numframes/each/CYCLES*0.9)), base=10, 
                               num=NDATA, endpoint=True, dtype=int)
        
        xatom = []
        for a in selatom:
            xatom.append(np.zeros((int(numframes/each/CYCLES),len(a),3),
                                  dtype=np.float32))
        xmol = []
        for m in selmol:
            xmol.append(np.zeros((int(numframes/each/CYCLES),m.n_residues,3),
                                 dtype=np.float32))
        
        #loop over all timesteps of the current part of the trajectory
        for t in range(int(single_time*numframes/CYCLES), 
                       int((single_time+1)*numframes/CYCLES), each):
            tt = int((t - int(single_time*numframes/CYCLES))/each)
            if VERBOSE == True and t%print_prop==0:
                logfile('      ...frame {} from {}'.format(tt+1, int(numframes/CYCLES/each)), log_name)
            
            #unwrap and revomve shift in the trajectory of the current timestep
            ts = universe.trajectory[t]
            pos, oldpos = unwrap_frame(ts.positions, oldpos, bond_list, ts.dimensions)
            ts.positions = pos
            
            #to make sure the script works even if the parts of trajectory 
            #differ in length in one frame
            if tt < len(xatom[0]):
                #calculate the positions of atoms or molecules
                for a, asel in zip(xatom, selatom):
                    a[tt] = asel.positions
                for m, msel in zip(xmol, selmol):
                    m[tt] = calc_mol_positions(msel)
        logfile('         ... done', log_name)
        cycle_msd_times[single_time, 1] = ttt.time()
        logfile('      -> Calculate MSD', log_name)
        #calculate the MSD from the positions and write it to output file
        for a, asel, out in zip(xatom, selatom, ATOMOUT):
            write_msd(int(numframes/CYCLES), lagtimes, asel, timestep, a, out, 
                      False, single_time, each)
        for m, msel, out in zip(xmol, selmol, MOLOUT):
            write_msd(int(numframes/CYCLES), lagtimes, msel, timestep, m, out, 
                      True, single_time, each)
        logfile('         ... done', log_name)
        cycle_msd_times[single_time, 2] = ttt.time()
    endtime = ttt.time()
    total_time = endtime-starttime
    logfile('Computation time: {} s'.format(round(total_time, 2)), log_name)
    logfile('Breakdown')
    logfile('=========')
    logfile('Universe creation:  {} s'.format(round(universe_time-starttime, 2)), log_name)
    logfile('Atom selection:     {} s'.format(round(selection_time-universe_time, 2)), log_name)
    logfile('MSD initialization: {} s'.format(round(initialization_time-selection_time, 2)), log_name)
    logfile('   Cycle times')
    logfile('   -----------')
    for single_cycle in range(CYCLES):
        logfile('   Trajectory preparation: {} s'.format(round(cycle_msd_times[single_cycle][1]-cycle_msd_times[single_cycle][0], 2 )), log_name)
        logfile('   MSD calculation:        {} s'.format(round(cycle_msd_times[single_cycle][2]-cycle_msd_times[single_cycle][1], 2)), log_name)
    logfile('------------------------------')
    logfile('Universe creation:  {} %'.format(round((universe_time-starttime)/total_time, 2)), log_name)
    logfile('Atom selection:     {} %'.format(round((selection_time-universe_time)/total_time, 2)), log_name)
    logfile('MSD initialization: {} %'.format(round((initialization_time-selection_time)/total_time, 2)), log_name)
    logfile('   Cycle times')
    logfile('   -----------')
    for single_cycle in range(CYCLES):
        logfile('   Trajectory preparation: {} %'.format(round((cycle_msd_times[single_cycle][1]-cycle_msd_times[single_cycle][0])/total_time, 2 )), log_name)
        logfile('   MSD calculation:        {} %'.format(round((cycle_msd_times[single_cycle][2]-cycle_msd_times[single_cycle][1])/total_time, 2)), log_name)



def calc_msd_multi(DATAFILE, DUMPFILE, ATOM=[], ATOMOUT=[], MOL=[], MOLOUT=[], 
             fractions = [0.5], regions = ['full'], group_by = 'residue',
             NDATA=100, TIMEFACTOR=1, CYCLES=1, dt=1, each=1, VERBOSE=False, log_name='msd.log', max_frames=-1):

    """A method to calculate the mean squared displacement (MSD) from a LAMMPS data and multiple trajectory file. 
    It is assumed that trajectory files are in the correct order. (Non uniform) overlap between the trajectories is allowed 
    and automatically accounted for.
    
    Parameters
    ----------
    DATAFILE : .data file
        The file containing the structure and topology.
    DUMPFILE : .tpr file or list of .tpr files
        The .lammpstrj file(s) containing the (parts of) the trajectory.
    ATOM : list, default = []
        List of strings that contains information for which single atoms the 
        MSD should be calculated. 
        The input strings are used as in MDanalysis.
    ATOMOUT : list, default = []
        List of strings that contains the name of the outputfiles 
        corresponding to ATOM.
    MOL : list, default = []
        List of strings that contains information for which molecules or part 
        of molecules the MSD should be calculated. 
        The input strings are used as in MDanalysis.
    MOLOUT : list, default = []
        List of strings that contains the name of the outputfiles 
        corresponding to MOL.
    NDATA : int, default = 100
        Number of data points for MSD calculation.
    TIMEFACTOR : double, default = 1
        Number between 0 and 1 that defines how much of the trajectory should 
        be used for MSD calculation.
    CYCLES : int, default = 1
        The number of parts in which the trajectory should be splitted. The 
        MSDs are calculated for each part individually.
    dt : float, default = 1
        Timestep, can not be inferred from Lammps data file.
    each : int, default = 1
        Can be used to skip frames.
    VERBOSE : bool, default = False
        Switch output of calculation on and off
    max_frames : int, default = -1
        Maximum number of frames to consider for MSD calculation. -1 means that all frames in a trajectory are taken into account.
        
    Returns
    -------
    None.
    
    """

    logfile('MSD Calculation', log_name, mode='w')
    logfile('===============')
    logfile('Author: Mirko Fischer', log_name)
    logfile('Version: 0.0.1', log_name)
    logfile('')
        
    starttime = ttt.time()
    logfile('computing MSD from {}, {}'.format(DATAFILE, DUMPFILE), log_name)
    
    #u = mda.Universe(datafile, topology_format='DATA')
    logfile('-> creating universe ...', log_name)
    universe = mda.Universe(DATAFILE, DUMPFILE, topology_format='DATA', format="LAMMPSDUMP", dt=dt)
    universe_time = ttt.time()
    logfile('   ... done', log_name)
    
    logfile('-> selecting atoms ...', log_name)
    #setup of general parameters
    selatom = []
    selmol = []

    ATOMOUT_NAME = copy.copy(ATOMOUT)
    MOLOUT_NAME = copy.copy(MOLOUT)

    ATOMOUT = []
    MOLOUT = []

    for region in regions:
        if region == 'full':
            for a, out in zip(ATOM, ATOMOUT_NAME):
                selection = universe.select_atoms(a)
                selatom.append(selection)
                ATOMOUT.append(f'reg_{region}_{out}')
            for m, out in zip(MOL, MOLOUT_NAME):
                selection = universe.select_atoms(m)
                selatom.append(selection)
                MOLOUT.append(f'reg_{region}_{out}')
        else:
            for fraction in fractions:
                for a, out in zip(ATOM, ATOMOUT_NAME):
                    selection = select_chain_region(universe, a, fraction=fraction, region=region, group_by=group_by)
                    selatom.append(selection)
                    ATOMOUT.append(f'reg_{region}_frac_{fraction}_{out}')
                
                for m, out in zip(MOL, MOLOUT_NAME):
                    selection = select_chain_region(universe, m, fraction=fraction, region=region, group_by=group_by)
                    selmol.append(selection)
                    MOLOUT.append(f'reg_{region}_frac_{fraction}_{out}')
    
    #specify which molecules should be unwraped
    wrap_atoms =universe.select_atoms('all') 
    wrap_bonds = wrap_atoms.bonds
    bond_list = []
    for b in wrap_bonds:
        bond = b.atoms.ids
        bond_list.append(bond)
    bond_list = np.array(bond_list)-1
    
    allatoms = universe.select_atoms("all")
    selection_time = ttt.time()
    logfile('   ... done', log_name)

    logfile('-> scanning trajectory...')
    trajectory_scan_results = process_trajectory(universe.trajectory, each, log_name, max_frames)
    selected_frames = trajectory_scan_results['frames']
    numframes = int(len(selected_frames)*TIMEFACTOR)
    if max_frames > 0 and numframes > max_frames:
        numframes = max_frames
    timestep = trajectory_scan_results['base_dt']
    logfile('   scanning results:')
    logfile('    total frames: {}'.format(trajectory_scan_results['total_frames']))
    logfile('    unique frames: {}'.format(trajectory_scan_results['unique_frames']))
    logfile('    duplicate frames: {}'.format(trajectory_scan_results['duplicate_frames']))
    logfile('    spacing frames: {}'.format(trajectory_scan_results['spacing_frames']))
    logfile('    selected frames: {}'.format(len(selected_frames)))
    logfile('    Timestep: {}'.format(timestep))
    logfile('   ... done')
    traj_preprocessing_time = ttt.time()
    logfile('-> computing MSD ...', log_name) 

    #initialize first timestep
    t = 0
    ts = universe.trajectory[selected_frames[0]]
    pos, oldpos = unwrap_frame(ts.positions, ts.positions, bond_list, ts.dimensions)
    initialization_time = ttt.time()

    print_prop = int(numframes/CYCLES/100)
    if print_prop == 0:
        print_prop = 1
    
    #do the calculations for each part of the trajectory
    cycle_msd_times = np.zeros((CYCLES, 3))
    for single_time in range(CYCLES):
        cycle_msd_times[single_time, 0] = ttt.time()
        logfile('   -> Working on Part {}/{}'.format(single_time+1, CYCLES), log_name)
        logfile('      -> Preparing trajectory', log_name)
        #setup individual parameters for each part of the trajectory
        lagtimes = np.logspace(0, (np.log10(numframes/CYCLES*0.9)), base=10, 
                               num=NDATA, endpoint=True, dtype=int)
        
        xatom = []
        for a in selatom:
            xatom.append(np.zeros((int(numframes/CYCLES),len(a),3),
                                  dtype=np.float32))
        xmol = []
        for m in selmol:
            xmol.append(np.zeros((int(numframes/CYCLES),m.n_residues,3),
                                 dtype=np.float32))
        
        #loop over all timesteps of the current part of the trajectory
        for t in range(int(single_time*numframes/CYCLES), 
                       int((single_time+1)*numframes/CYCLES)):
            tt = int((t - int(single_time*numframes/CYCLES)))
            #print(t, tt, print_prop)
            if VERBOSE == True and tt%print_prop==0:
                logfile('      ...frame {} from {}'.format(tt+1, int(numframes/CYCLES)), log_name)
            
            #unwrap and revomve shift in the trajectory of the current timestep
            ts = universe.trajectory[selected_frames[t]]
            pos, oldpos = unwrap_frame(ts.positions, oldpos, bond_list, ts.dimensions)
            ts.positions = pos
            
            #to make sure the script works even if the parts of trajectory 
            #differ in length in one frame
            if tt < len(xatom[0]):
                #calculate the positions of atoms or molecules
                for a, asel in zip(xatom, selatom):
                    a[tt] = asel.positions
                for m, msel in zip(xmol, selmol):
                    m[tt] = calc_mol_positions(msel)
        logfile('         ... done', log_name)
        cycle_msd_times[single_time, 1] = ttt.time()
        logfile('      -> Calculate MSD', log_name)
        #calculate the MSD from the positions and write it to output file
        for a, asel, out in zip(xatom, selatom, ATOMOUT):
            write_msd(int(numframes*each/CYCLES), lagtimes, asel, timestep, a, out, 
                      False, single_time, each)
        for m, msel, out in zip(xmol, selmol, MOLOUT):
            write_msd(int(numframes*each/CYCLES), lagtimes, msel, timestep, m, out, 
                      True, single_time, each)
        logfile('         ... done', log_name)
        cycle_msd_times[single_time, 2] = ttt.time()
    endtime = ttt.time()
    total_time = endtime-starttime
    logfile('Computation time: {} s'.format(round(total_time, 2)), log_name)
    logfile('Breakdown')
    logfile('=========')
    logfile('Universe creation:  {} s'.format(round(universe_time-starttime, 2)), log_name)
    logfile('Atom selection:     {} s'.format(round(selection_time-universe_time, 2)), log_name)
    logfile('Traj preprocess:    {} s'.format(round(traj_preprocessing_time-selection_time, 2)), log_name)
    logfile('MSD initialization: {} s'.format(round(initialization_time-traj_preprocessing_time, 2)), log_name)
    logfile('   Cycle times')
    logfile('   -----------')
    for single_cycle in range(CYCLES):
        logfile('   Trajectory preparation: {} s'.format(round(cycle_msd_times[single_cycle][1]-cycle_msd_times[single_cycle][0], 2 )), log_name)
        logfile('   MSD calculation:        {} s'.format(round(cycle_msd_times[single_cycle][2]-cycle_msd_times[single_cycle][1], 2)), log_name)
    logfile('------------------------------')
    logfile('Universe creation:  {} %'.format(round((universe_time-starttime)/total_time, 2)), log_name)
    logfile('Atom selection:     {} %'.format(round((selection_time-universe_time)/total_time, 2)), log_name)
    logfile('Traj preprocess:    {} %'.format(round((traj_preprocessing_time-selection_time)/total_time, 2)), log_name)
    logfile('MSD initialization: {} %'.format(round((initialization_time-traj_preprocessing_time)/total_time, 2)), log_name)
    logfile('   Cycle times')
    logfile('   -----------')
    for single_cycle in range(CYCLES):
        logfile('   Trajectory preparation: {} %'.format(round((cycle_msd_times[single_cycle][1]-cycle_msd_times[single_cycle][0])/total_time, 2 )), log_name)
        logfile('   MSD calculation:        {} %'.format(round((cycle_msd_times[single_cycle][2]-cycle_msd_times[single_cycle][1])/total_time, 2)), log_name)