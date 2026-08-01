from sklearn.decomposition import PCA
from matplotlib.lines import Line2D
from pyace.basis import ACEBBasisSet
from pyace.asecalc import PyACECalculator
from dscribe.descriptors import SOAP, LMBTR, ACSF
import seaborn as sn


import yaml
def plot_pca_descriptors(path, atoms_per_mol=8, desc='ace', plot_type='mols', verbose=False, save_loc=None, r_cut=5.0, ignore_n=[6,7]):
    """Perform PCA and plot normalized first two principle components of descriptors"""
    
    if desc == 'ace':
        file = os.path.join(path, 'output_potential.yaml')
        calc = PyACECalculator(file)
    elif desc == 'soap':
        species = ["C", "H"]
        n_max = 4
        l_max = 2
        soap = SOAP(
            species=species,
            periodic=True,
            r_cut=r_cut,
            n_max=n_max,
            l_max=l_max,
        )
    elif desc == 'mbtr':
        species = ["C", "H"]
        mbtr = LMBTR(
            species = species,
            geometry={"function": "inverse_distance"},
            grid={"min": 0, "max": 1, "n": 100, "sigma": 0.1},
            weighting={"function": "exp", "scale": 0.5, "threshold": 1e-3},
            periodic=True,
            normalization="l2",
        )
    elif desc == 'acsf':
        species = ["C", "H"]
        acsf = ACSF(
            species=species,
            r_cut=r_cut,
            g2_params=[[1, 1], [1, 2], [1, 3]],
            g4_params=[[1, 1, 1], [1, 2, 1], [1, 1, -1], [1, 2, -1]],
        )

    colors = sn.color_palette('colorblind')

    data = pd.read_pickle(os.path.join(path, 'fitting_data_info.pckl.gzip'), compression='gzip')
    l_data = len(data)
    #print(len(data.iloc[-1]['ase_atoms'].positions))
    
    descriptor_list = []

    n_mols = []
    
    for i in range(l_data):
        #try:
        atoms = data['ase_atoms'].iloc[i]

        if desc == 'ace':
            atoms.calc = calc
            energy = atoms.get_potential_energy()
            s = atoms.calc.projections
        elif desc == 'soap':
            s = soap.create(atoms, n_jobs=2)
        elif desc == 'mbtr':
            s = mbtr.create(atoms, n_jobs=8)
        elif desc == 'acsf':
            s = acsf.create(atoms, n_jobs=8)
        
        if i == 0:
            print('Descriptor Shape: {}'.format(s.shape))
        #except:
           # pass
        for s_val in s:
            descriptor_list.append(s_val)
            n_mols.append(len(atoms.positions))
    #    descriptor_list.appen([i*26*8:(i+1)*26*8,...] = s
    descriptor_list = np.array(descriptor_list)
    n_mols = np.array(n_mols)

    mol_counter = []
    unique = np.unique(n_mols)
    print(unique)
    print(ignore_n)
    unique_new = []
    for u in unique:
        n_mol = int(u/atoms_per_mol)
        if n_mol not in ignore_n:
            mol_counter.append(np.where(n_mols == u))
            unique_new.append(u)
    unique = np.array(unique_new)

    pca = PCA(n_components=2)
    trafo_descriptor = pca.fit_transform(descriptor_list)
    trafo_descriptor /= np.max(trafo_descriptor, axis=0)
    for i in range(len(mol_counter)):
        c = mol_counter[-i-1]
        n_mol = int(unique[-i-1]/atoms_per_mol)
        if plot_type == 'mols':
            plt.scatter(trafo_descriptor[c,0], trafo_descriptor[c,1], s=3, label='{} molecules'.format(n_mol), color=colors[i])

        elif plot_type == 'types':
            c1 = []
            c2 = []
            c3 = []
            monomers = int((atoms_per_mol-2)/3)
            #print(c)
            #print(n_mol, monomers)
            for k in range(c[0][0], c[0][-1], atoms_per_mol):
                for j in range(monomers-2):
                    c2.append(k+j+1)
                c1.append(k)
                c1.append(k+monomers-1)
                for j in range(k+monomers, k+atoms_per_mol):
                    c3.append(j)
            c1 = np.array(c1)
            c2 = np.array(c2)
            c3 = np.array(c3)
            #print(c1[:20])
            #print(c2[:20])
            #print(c3[:20])
    
            plt.scatter(trafo_descriptor[c1,0], trafo_descriptor[c1,1], s=3, color='blue')
            if len(c2)>0:
                plt.scatter(trafo_descriptor[c2,0], trafo_descriptor[c2,1], s=3, color='red')
            plt.scatter(trafo_descriptor[c3,0], trafo_descriptor[c3,1], s=3, color='green')

    if plot_type == 'mols':
        custom_elements = [Line2D([0], [0], marker='o', color=colors[i], linestyle='None',
                                  markerfacecolor=colors[i],
                                  label = '{} molecules'.format(int(unique[-i-1]/atoms_per_mol))) for i in range(len(mol_counter))]
        plt.legend(handles=custom_elements,
                   frameon=True)
    elif plot_type == 'types':
        if len(c2)>0:
            custom_elements = [
                Line2D([0], [0], marker='o', color='blue', linestyle='None', label='CT3', markerfacecolor='blue'),
                Line2D([0], [0], marker='o', color='red', linestyle='None', label='CT2', markerfacecolor='red'),
                Line2D([0], [0], marker='o', color='green', linestyle='None', label='HC', markerfacecolor='green')
            ]
        else:
            custom_elements = [
                Line2D([0], [0], marker='o', color='blue', linestyle='None', label='CT3', markerfacecolor='blue'),
                Line2D([0], [0], marker='o', color='green', linestyle='None', label='HC', markerfacecolor='green')
            ]

        # Add both original and custom labels to legend
        plt.legend(
            handles=custom_elements,
            frameon=True
        )
    
    plt.xlabel('PCA 1 / a.u.')
    plt.ylabel('PCA 2 / a.u.')
    if desc == 'soap':
        plt.title('SOAP descriptors')
    if desc == 'mbtr':
        plt.title('MBTR descriptors')
    if desc == 'acsf':
        plt.title('ACSF descriptors')
    elif desc == 'ace':
        plt.title('ACE descriptors')
    plt.tight_layout()
    if save_loc: plt.savefig(save_loc)
    plt.show()