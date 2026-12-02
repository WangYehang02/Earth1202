"""A pre-registered secondary: retain only phase edits supported by TRAIN units."""
import numpy as np
def gate(parent,primary,allow):
    out=np.where(np.asarray(allow,bool)[None,:],primary,parent).copy();bad=np.isfinite(out).all(1)&(out[:,0]>=out[:,1]);out[bad]=parent[bad]
    assert not (np.isfinite(parent)&~np.isfinite(out)).any()
    return out
