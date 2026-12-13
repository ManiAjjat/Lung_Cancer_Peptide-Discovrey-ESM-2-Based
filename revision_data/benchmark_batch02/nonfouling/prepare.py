"""Rebuild this task using the shared Batch 02 procedure."""
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_batch02 import prepare

if __name__ == "__main__":
    prepare(Path(__file__).resolve().parent.name)
