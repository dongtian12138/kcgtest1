from 轴对称 import *
def solve(what,m,kind):
    if kind=='r':a=Solid(what,m,kp=12000.,beta=.25)
    elif kind=='log':a=Solid(what,m,kp=12000.,beta=.25,vol_log=True)
    else:raise ValueError('r or log')
    a.run(80*m,suffix='_'+kind)
if __name__=='__main__':
    for what in sys.argv[1].split(','):
        for m in sys.argv[2].split(','):solve(what,int(m),sys.argv[3])
