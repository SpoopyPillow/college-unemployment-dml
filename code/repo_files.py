"""Finds an output file anywhere in the repo by name, so the report scripts work
whatever the result folders are called (e.g. results/causal or Results/Causal)."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def find(name: str) -> Path:
    hits = sorted(p for p in REPO_ROOT.rglob(name)
                  if ".git" not in p.parts and ".ipynb_checkpoints" not in p.parts)
    if not hits:
        raise FileNotFoundError(f"{name} was not found anywhere in {REPO_ROOT}")
    return hits[0]
