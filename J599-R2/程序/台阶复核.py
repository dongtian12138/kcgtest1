from 波垫 import run
from 支承标定 import z0
if __name__=='__main__':
    for label,x in [('minus5',-.005),('plus10',.010),('plus30',.030)]:
        run('c_rim_'+label,44,7,2,nsteps=80,annular=True,strict=True,shoulder=z0+x)
