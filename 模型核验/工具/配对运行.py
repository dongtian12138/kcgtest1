from 对接台 import *
from concurrent.futures import ThreadPoolExecutor
cases=[
 ('无针试验',9,30,2,0,7680,10),('满针对照',15,30,2,0,7680,10),
 ('无针反相',9,30,2,60,7680,10),('满针反相',15,30,2,60,7680,10),
 ('无针慢速',9,13,2,0,7680,10),('满针慢速',15,13,2,0,7680,10),
 ('无针加密',9,30,2,0,15360,10),('满针加密',15,30,2,0,15360,10),
 ('无针轻压',9,30,0,0,7680,10),('无针预压',9,30,5,0,7680,10),
 ('无针柔性',9,30,2,0,7680,3),('无针硬握',9,30,2,0,7680,30)]
def trial(c):
    tag,mask,v,F,phase,hz,K=c
    f=TEMP/(tag+'.json')
    if (TEMP/(tag+'.f64')).exists():
        if f.exists():assert json.loads(f.read_text())['raw']==sha(TEMP/(tag+'.f64'))
        else: print('inflight',tag,flush=True)
        return
    if shutil.disk_usage(TEMP).free<310*2**30:raise RuntimeError('disk headroom')
    cmd=[sys.executable,'-Bu',here/'对接台.py',tag,'--mask',str(mask),'--rate',str(v),'--feed',str(F),'--theta',str(phase),'--hz',str(hz),'--stiff',str(K),'--damp',str(.022*math.sqrt(K/10.))]
    with (TEMP/(tag+'.log')).open('x')as fp:
        p=sp.run(cmd,stdout=fp,stderr=sp.STDOUT)
    print('finished',tag,p.returncode,flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(int(sys.argv[1]))as pool:
        list(pool.map(trial,cases))
