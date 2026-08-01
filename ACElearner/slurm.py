import os
from pathlib import Path

from ACElearner.handle_yaml import load_yaml_config


class SafeDict(dict):
    """Leave unknown placeholders untouched instead of raising KeyError."""
    def __missing__(self, key):
        return "{" + key + "}"


def load_yaml(path):
    if path==None:
        package_dir = os.path.dirname(os.path.abspath(__file__))
        defaults_path = os.path.join(package_dir, 'templates', 'slurm_defaults.yaml')
        slurm_file = load_yaml_config(defaults_path)
    else:
        slurm_file = load_yaml_config(path)
    return slurm_file


def merge_configs(*configs):
    """Merge configs in order. Lists concatenate; scalars get overridden."""
    result = {}
    for cfg in configs:
        for key, value in cfg.items():
            if isinstance(value, list) and isinstance(result.get(key), list):
                result[key] = result[key] + value
            else:
                result[key] = value
    return result


def _substitute(text, values):
    """Replace {placeholders} in a string using forgiving substitution."""
    return text.format_map(SafeDict(values))


def generate_slurm(
    program,
    config_path="config.yaml",
    output_path=None,
    **placeholders,
):
    """
    Generate a SLURM script from the YAML config.

    Parameters
    ----------
    program : str
        Top-level program key in the YAML (e.g. 'pace', 'lammps').
    config_path : str or Path
        Path to the YAML config file.
    output_path : str or Path, optional
        If given, the rendered script is written to this file.
    **placeholders
        Values to substitute into {placeholders}, e.g.
        job_name='myrun', input_file='in.yaml', lmp_file='lmp'.

    Returns
    -------
    str
        The rendered SLURM script.
    """
    data = load_yaml(config_path)

    defaults = data.get("defaults", {})

    if program not in data:
        available = [k for k in data if k != "defaults"]
        raise ValueError(
            f"Program '{program}' not found. Available: {available}"
        )
    program_cfg = data[program]

    # Merge defaults -> program (lists concatenate, scalars overridden)
    config = merge_configs(defaults, program_cfg)

    sbatch_options = config.get("sbatch_options", [])
    setup_commands = config.get("setup_commands", [])
    execution_lines = config.get("execution_lines", [])

    # Substitute placeholders everywhere they may appear
    sbatch_options = [_substitute(o, placeholders) for o in sbatch_options]
    setup_commands = [_substitute(c, placeholders) for c in setup_commands]
    execution_lines = [_substitute(e, placeholders) for e in execution_lines]

    # Build the script
    lines = ["#!/bin/bash"]
    lines += [f"#SBATCH {opt}" for opt in sbatch_options]
    lines.append("")
    lines.append("# ---- Environment setup ----")
    lines += setup_commands
    lines.append("")
    lines.append("# ---- Execution ----")
    lines += execution_lines
    lines.append("")  # trailing newline

    script = "\n".join(lines)

    if output_path is not None:
        Path(output_path).write_text(script)

    return script