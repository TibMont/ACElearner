"""
Generation of all-atomistic polymer chains.
"""

import numpy as np

def tetrahedral_directions_from_bonds(bonds):
    """
    bonds : list of normalized bond vectors pointing AWAY from carbon
    returns hydrogen directions completing tetrahedron
    """
    import numpy as np

    bonds = [b/np.linalg.norm(b) for b in bonds]

    if len(bonds) == 1:
        # CH3 case
        b = bonds[0]

        # create orthonormal frame
        if abs(b[0]) < 0.9:
            u = np.cross(b, [1,0,0])
        else:
            u = np.cross(b, [0,1,0])
        u /= np.linalg.norm(u)
        v = np.cross(b, u)

        # tetrahedral angle components
        cos_t = 1/3
        sin_t = np.sqrt(8/9)

        dirs = []
        for phi in [0, 2*np.pi/3, 4*np.pi/3]:
            d = cos_t * b + sin_t * (np.cos(phi)*u + np.sin(phi)*v)
            dirs.append(d)

        # flip so hydrogens point away
        return [-d for d in dirs]

    elif len(bonds) == 2:
        # CH2 case
        b1, b2 = bonds

        # bisector pointing away
        axis = -(b1 + b2)
        axis /= np.linalg.norm(axis)

        # perpendicular direction
        perp = np.cross(b1, b2)
        perp /= np.linalg.norm(perp)

        cos_t = np.sqrt(1/3)
        sin_t = np.sqrt(2/3)

        d1 = cos_t * axis + sin_t * perp
        d2 = cos_t * axis - sin_t * perp

        return [d1, d2]

def generate_pe_chain(
        N,
        bond_length_cc=1.54,
        bond_angle_ccc=112.0,
        bond_ch=1.09,
        min_dist_c=1.50,
        min_dist_h=1.05,
        max_tries=10,
        add_hydrogen=True):

    theta = np.deg2rad(bond_angle_ccc)

    # ---------------------------
    # Step 1: Build backbone
    # ---------------------------
    backbone = np.zeros((N,3))
    backbone[1] = np.array([bond_length_cc,0,0])
    backbone[2] = backbone[1] + bond_length_cc * np.array(
        [np.cos(np.pi-theta), np.sin(np.pi-theta),0])

    for i in range(2, N-1):
        b1 = backbone[i] - backbone[i-1]
        b2 = backbone[i-1] - backbone[i-2]
        e1 = b1 / np.linalg.norm(b1)
        e2 = b2 / np.linalg.norm(b2)

        n = np.cross(e2, e1)
        if np.linalg.norm(n) < 1e-6:
            n = np.array([1,0,0])
        n /= np.linalg.norm(n)
        b = np.cross(e1, n)

        for attempt in range(max_tries):
            r = np.random.rand()
            if r < 0.7:
                phi = np.pi
            if r < 0.85:
                phi = np.deg2rad(60)
            else:
                phi = np.deg2rad(-60)

            new_dir = (
                -np.cos(theta)*e1 +
                np.sin(theta)*(np.cos(phi)*b + np.sin(phi)*n)
            )

            proposed = backbone[i] + bond_length_cc * new_dir
            dists = np.linalg.norm(backbone[:i+1] - proposed, axis=1)

            if np.all(dists >= min_dist_c):
                backbone[i+1] = proposed
                break
            elif attempt == max_tries-1:
                # fallback trans
                phi = np.pi
                new_dir = (
                    -np.cos(theta)*e1 +
                    np.sin(theta)*(np.cos(phi)*b + np.sin(phi)*n)
                )
                backbone[i+1] = backbone[i] + bond_length_cc * new_dir

    # ---------------------------
    # Step 2: store carbons first
    # ---------------------------
    coords = backbone.tolist()
    atom_types = ['C'] * N

    bonds = []
    for i in range(N-1):
        bonds.append((i, i+1))

    if not add_hydrogen:
        return coords, atom_types, bonds
        
    else:
        # ---------------------------
        # Step 3: generate hydrogens
        # ---------------------------
        H_coords = []
        H_bonds = []
        
        for i in range(N):
        
            C_pos = backbone[i]
        
            # neighbor bond vectors
            bonds_vec = []
        
            if i > 0:
                v = backbone[i-1] - C_pos
                bonds_vec.append(v/np.linalg.norm(v))
        
            if i < N-1:
                v = backbone[i+1] - C_pos
                bonds_vec.append(v/np.linalg.norm(v))
        
            # tetrahedral hydrogen directions
            H_dirs = tetrahedral_directions_from_bonds(bonds_vec)
        
            for d in H_dirs:
        
                for attempt in range(max_tries):
        
                    # small rotational jitter
                    jitter = np.random.normal(scale=0.02, size=3)
                    direction = d + jitter
                    direction /= np.linalg.norm(direction)
        
                    H_pos = C_pos + bond_ch * direction
        
                    all_coords = np.vstack([coords, H_coords]) if H_coords else np.array(coords)
                    dists = np.linalg.norm(all_coords - H_pos, axis=1)
        
                    if np.all(dists >= min_dist_h):
                        idx = N + len(H_coords)
                        H_coords.append(H_pos)
                        H_bonds.append((i, idx))
                        break
        
                    elif attempt == max_tries-1:
                        idx = N + len(H_coords)
                        H_coords.append(H_pos)
                        H_bonds.append((i, idx))
    
        # ---------------------------
        # Step 4: append hydrogens
        # ---------------------------
        coords = np.vstack([coords, H_coords])
        atom_types += ['H'] * len(H_coords)
        bonds += H_bonds
    
        return coords, atom_types, bonds
