"""One mechanistically selected projection: remove the lone readout axis 514. No threshold selection."""
from retrieval import *
def drop(t):
    z=t.clone()
    z[...,514]=0
    return desc(z)
if __name__=='__main__':
    run(Matcher(processor=drop,wait=True),'project514',wait=True)
