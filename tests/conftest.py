import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

RACINE = Path(__file__).resolve().parent.parent
for partie in ("regression-immobilier", "regression-regularisee-mlops", "segmentation-non-supervisee"):
    sys.path.insert(0, str(RACINE / partie / "scripts"))
