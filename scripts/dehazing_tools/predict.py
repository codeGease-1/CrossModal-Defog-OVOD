"""Strict reproducible public entry; backend policy matches reported FP32 test scores."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.dehazing.common import seed_all
from scripts.dehazing_runtime.predict import main
if __name__=="__main__":
    seed_all(42)
    main()
