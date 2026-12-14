"""Precipitation step 5: prepares the normal-score and hybrid-parameter arrays of the production grid with the functions of precipitation_hybrid_grid.py.
"""
import os
DATA_ROOT = os.environ.get("ANAHITA_DATA_ROOT", "/path/to/ANAHITA_inputs")  # single configurable root of all inputs and outputs
import sys, importlib.util
from pathlib import Path
import numpy as np, pandas as pd
R = Path(DATA_ROOT + '/precipitation_work')
spec = importlib.util.spec_from_file_location('prod', R / 'code/precipitation_hybrid_grid.py'); prod = importlib.util.module_from_spec(spec); spec.loader.exec_module(prod)
sys.argv = [sys.argv[0]]; args = prod.parse_args()
ws = prod.ensure_inputs(args); dates = pd.DatetimeIndex(np.load(ws / 'dates_1985_2020.npy'))
print(prod.prepare_normal_score(args, ws, dates)); a = prod.load_hybrid_parameters(args.hybrid_h5, ws)
print({k: float(v.mean()) for k, v in a.items()}, args.support_dir, args.hybrid_h5, args.two_stage_cache)
