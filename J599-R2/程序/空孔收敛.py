"""Independent calculations with and without a socket contact, zero plug pins."""
from 轴对称 import *
def solve(m,variant='empty'):
    a=Solid('lip',m,kp=12000.,beta=.25,vol_log=True,socket_metal=variant=='socket')
    return a.run(m*80,suffix='_'+variant)
if __name__=='__main__':
    for m in sys.argv[1].split(','):solve(int(m),sys.argv[2])
