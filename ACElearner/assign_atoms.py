import yaml
import re
from ACElearner.topology_utils import get_neigh_dict

# ── helpers ──────────────────────────────────────────────────────────────

def load_atom_type_rules(yaml_path):
    with open(yaml_path) as f:
        return yaml.safe_load(f)


def _match_condition(e_dict, match_dict):
    """
    Return True if every element→count constraint in *match_dict*
    is satisfied by *e_dict*.

    Values can be:
      - plain ints   → exact match
      - strings like ">0", ">=2", "<3", "<=1", "!=0"
    """
    for element, value in match_dict.items():
        actual = e_dict.get(element, 0)

        if isinstance(value, int):
            if actual != value:
                return False

        elif isinstance(value, str):
            m = re.match(r'^(>=|<=|!=|>|<)(\d+)$', value.strip())
            if not m:
                raise ValueError(f"Cannot parse condition: '{value}'")

            op = m.group(1)
            threshold = int(m.group(2))          # only the digit part

            if op == ">"  and not (actual >  threshold): return False
            if op == ">=" and not (actual >= threshold): return False
            if op == "<"  and not (actual <  threshold): return False
            if op == "<=" and not (actual <= threshold): return False
            if op == "!=" and not (actual != threshold): return False

        else:
            raise ValueError(
                f"Unexpected type for condition value: {type(value)} ({value})"
            )

    return True


# ── recursive rule evaluator ─────────────────────────────────────────────

def _resolve(rules, e_dict, idx_dict, neighbours, mol, all_atoms):
    """Walk *rules* top-to-bottom; return the first matching atom-type str."""

    for rule in rules:

        # 1. check guard
        if "match" in rule:
            if not _match_condition(e_dict, rule["match"]):
                continue                       # guard failed → next rule

        # 2. direct assignment (leaf node)
        if "assign" in rule:
            return rule["assign"]

        # 3. pivot into a single neighbour's context
        if "check_neighbor" in rule:
            cn = rule["check_neighbor"]
            nb_idx = idx_dict[cn["element"]][cn.get("index", 0)]
            nb_atom = all_atoms[nb_idx]
            nb_e, nb_ix = get_neigh_dict(nb_atom, neighbours, mol)

            result = _resolve(
                cn["sub_rules"], nb_e, nb_ix,
                neighbours, mol, all_atoms,
            )
            if result is not None:
                return result

        # 4. any-neighbour check
        if "check_any_neighbor" in rule:
            can       = rule["check_any_neighbor"]
            elem      = can["element"]
            condition = can["condition"]
            found = False
            for ni in idx_dict.get(elem, []):
                ni_e, _ = get_neigh_dict(all_atoms[ni], neighbours, mol)
                if _match_condition(ni_e, condition):
                    found = True
                    break
            return can["if_true"] if found else can["if_false"]

    return None          # nothing matched at this level


# ── public interface (drop-in replacement) ───────────────────────────────

def assign_atom_types(mol, neighbours, rules_file):
    """
    Parameters
    ----------
    mol        : RDKit Mol
    neighbours : <your neighbour data structure>
    rules      : dict  – the ``atom_type_rules`` section loaded from YAML

    Returns
    -------
    atom_types : dict   {atom_idx: atom_type_string}
    """
    rules = load_atom_type_rules(rules_file)
    
    all_atoms  = mol.GetAtoms()
    atom_types = {}

    for atom in all_atoms:
        symbol = atom.GetSymbol()
        idx    = int(atom.GetIdx())
        e_dict, idx_dict = get_neigh_dict(atom, neighbours, mol)

        if symbol not in rules:
            raise ValueError(f"No rules defined for element '{symbol}'")

        atype = _resolve(
            rules[symbol], e_dict, idx_dict,
            neighbours, mol, all_atoms,
        )
        if atype is None:
            raise ValueError(
                f"Atom type not implemented for atom {idx} "
                f"({symbol}, neighbours={e_dict})"
            )
        atom_types[idx] = atype

    return atom_types

