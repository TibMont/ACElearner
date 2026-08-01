#Generated with gpt-oss-120b

import MDAnalysis as mda
import numpy as np
from typing import List, Tuple, Union

# ----------------------------------------------------------------------
# Helper that returns **one** slice (left/middle/right) or **two** slices
# (left+right) for a given region.  For the 'ends' case it also guarantees
# at least one atom per end and emits a warning if that exceeds the
# requested fraction.
# ----------------------------------------------------------------------
def region_slices(
    n: int,
    fraction: float,
    region: str,
    chain_id: Union[int, str] = None   # used only for logging in the 'ends' case
) -> Union[slice, Tuple[slice, slice]]:
    """
    Parameters
    ----------
    n        : int   – number of candidate atoms in the current chain
    fraction : float – desired fraction of those atoms (0 < fraction <= 1)
    region   : str   – 'left', 'middle', 'right' or 'ends'
    chain_id : int or str, optional
        Identifier of the chain (resid or segid) – used only for a warning
        message when `region == 'ends'`.

    Returns
    -------
    slice or (slice, slice)
        * For 'left', 'middle', 'right' a single slice object.
        * For 'ends' a tuple ``(left_slice, right_slice)``.
    """
    if n == 0:
        raise ValueError("region_slices called with n == 0")
    if not (0 < fraction <= 1):
        raise ValueError("fraction must be in (0, 1]")

    # ----- how many atoms do we *want* to keep? (nearest integer, at least 1) -----
    n_wanted = max(1, int(round(fraction * n)))

    # ------------------------------------------------------------------
    # Simple cases (left, middle, right)
    # ------------------------------------------------------------------
    if region == 'left':
        return slice(0, n_wanted)

    if region == 'right':
        return slice(n - n_wanted, n)

    if region == 'middle':
        start = (n - n_wanted) // 2          # centre as symmetrically as possible
        stop  = start + n_wanted
        return slice(start, stop)

    # ------------------------------------------------------------------
    # 'ends' – symmetric selection from both termini
    # ------------------------------------------------------------------
    if region == 'ends':
        # We *must* keep at least one atom on each side.
        # The minimal number of atoms we can keep is therefore 2
        # (unless the chain itself has only one atom, see below).
        min_needed = 2 if n > 1 else 1

        # If the fraction would give fewer atoms than the minimum,
        # we have to increase the count and warn the user.
        if n_wanted < min_needed:
            # Issue a notification (both logger and plain print for safety)
            msg = (
                f"[WARNING] Chain {chain_id!s}: requested fraction {fraction:.3f} "
                f"would keep only {n_wanted} atom(s) (n={n}), but the 'ends' "
                f"option requires at least {min_needed} atom(s) (one per end). "
                f"The selection will be enlarged to {min_needed} atom(s)."
            )
            print(msg)
            print(msg)               # ensures the message appears even if logging is silenced
            n_keep = min_needed
        else:
            n_keep = n_wanted

        # Split the total number to keep into left/right parts.
        # We keep the split as even as possible.
        left_keep  = n_keep // 2
        right_keep = n_keep - left_keep   # guarantees left_keep + right_keep = n_keep

        # Edge case: chain length = 1 → we can only take that single atom.
        if n == 1:
            left_slice = slice(0, 1)
            right_slice = slice(0, 0)   # empty slice, will be ignored later
        else:
            left_slice  = slice(0, left_keep)
            right_slice = slice(n - right_keep, n)

        return (left_slice, right_slice)

    # ------------------------------------------------------------------
    raise ValueError("region must be 'left', 'middle', 'right' or 'ends'")


def select_chain_region(u, type_sel, fraction=0.5, region='middle', group_by='residue'):
    
    # ----------------------------------------------------------------------
    # 1) First‑pass selection – all atoms whose type is in the user list
    # ----------------------------------------------------------------------
    type_atoms = u.select_atoms(type_sel)
    
    # ----------------------------------------------------------------------
    # 2) Loop over each polymer chain (residue or segment) and keep the
    #    requested fraction from the chosen region.
    # ----------------------------------------------------------------------
    selected_per_chain: List[mda.core.groups.AtomGroup] = []
    
    # Choose the iterator that matches the grouping you want
    if group_by == 'residue':
        iterator = u.residues
    elif group_by == 'segment':
        iterator = u.segments
    else:
        raise ValueError("group_by must be either 'residue' or 'segment'")
    
    for grp in iterator:                     # one iteration per chain
        # a) atoms of the desired types that belong to this chain
        atoms_in_grp = grp.atoms.select_atoms(type_sel)
        n = len(atoms_in_grp)
    
        if n == 0:
            continue                         # nothing to keep for this chain
    
        # b) Obtain the slice(s) that correspond to the requested region/fraction
        #    Pass the chain identifier so that the warning can mention it.
        chain_id = grp.resid if group_by == 'residue' else grp.segid
        sl = region_slices(n, fraction, region, chain_id=chain_id)
    
        # c) Append the appropriate AtomGroup(s)
        if isinstance(sl, slice):            # left, middle or right
            selected_per_chain.append(atoms_in_grp[sl])
        else:                                # tuple -> symmetric ends
            left_slice, right_slice = sl
            # Left slice (may be empty if n==1)
            if left_slice.stop > left_slice.start:
                selected_per_chain.append(atoms_in_grp[left_slice])
            # Right slice (may be empty if n==1)
            if right_slice.stop > right_slice.start:
                selected_per_chain.append(atoms_in_grp[right_slice])

    # ----------------------------------------------------------------------
    # 3) Merge everything into ONE AtomGroup
    # ----------------------------------------------------------------------
    if selected_per_chain:
        all_indices = np.concatenate([ag.indices for ag in selected_per_chain])
        selected_atoms = mda.core.groups.AtomGroup(all_indices, u)
    else:
        selected_atoms = u.select_atoms('none')   # empty selection – safe fallback
    
    # ----------------------------------------------------------------------
    # 4) Summary / sanity check
    # ----------------------------------------------------------------------
    print("\n=== Selection summary ===========================================")
    print(f"Atom types requested               : {type_sel}")
    print(f"Total atoms of those types in sys  : {len(type_atoms)}")
    print(f"Number of chains (by {group_by})      : {iterator.n_residues}")
    print(f"Chains that contributed atoms      : {len(selected_per_chain)}")
    print(f"Requested fraction per chain       : {fraction:.3f}")
    print(f"Region from which fraction taken   : {region}")
    print(f"Atoms finally kept                 : {len(selected_atoms)}")
    if iterator.n_residues:
        avg = len(selected_atoms) / iterator.n_residues
        print(f"Average atoms kept per chain       : {avg:.2f}")
    print("===================================================================\n")

    return selected_atoms