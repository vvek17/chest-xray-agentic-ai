"""Load Python files that live inside the research folders.

The research folders are named like the paper sections, for example
research/05_hybrid_model. Python cannot import a folder whose name starts
with a number, so these files are loaded by their path instead.
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(relative_path, name):
    """Load one .py file, for example load("research/05_hybrid_model/controller.py", "hybrid_controller")."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def hybrid_controller():
    """The controller that combines MedSigLIP and MedGemma (paper Section VI-E)."""
    return load("research/05_hybrid_model/controller.py", "hybrid_controller")
