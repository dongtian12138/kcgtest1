from pathlib import Path
import json
import numpy as np
data=Path(__file__).resolve().parents[1]
config=json.loads((data/'spec.json').read_text())
def read_axes():
    """x,y of /20 as seen looking into the receptacle, +y is the master key, in contact ID order."""
    return np.loadtxt(data/'contacts.csv',delimiter=',',skiprows=1,usecols=(3,4))
