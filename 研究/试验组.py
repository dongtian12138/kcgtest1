"""One-shot, bounded CPU and disk experiment. Never touches other campaigns."""
from 起点 import *
import time,concurrent.futures,threading,signal
guard=threading.Lock()
def mem():
    return int(next(i.split()[1] for i in Path('/proc/meminfo').read_text().splitlines() if i.startswith('MemAvailable:')))/2**20
def free():return shutil.disk_usage(W).free/2**30
def launch(task):
    v,idx,*rest=task.split('_')
    assert v.isidentifier() and idx.isdigit()
    log=T/'日志'/(task+'.log')
    if (T/'预验'/task/'status.json').exists():return
    with guard:
        while mem()<6 or free()<314:time.sleep(5)
        with log.open('a') as file:
            cmd=[sys.executable,'-Bu',W/'研究/末段.py',v,idx]
            if rest:cmd+=['--start',rest[0]]
            p=subprocess.Popen(cmd,stdout=file,stderr=subprocess.STDOUT,start_new_session=True)
            print(time.ctime(),task,'start',p.pid,round(free(),2),round(mem(),1),flush=True)
            time.sleep(1.)
    while p.poll() is None:
        if free()<308 or mem()<2.4:
            if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
            p.wait()
            raise RuntimeError(('Stopped to protect reserve',task))
        time.sleep(2)
    print(time.ctime(),task,'done',p.returncode,round(free(),2),round(mem(),1),flush=True)
    if p.returncode:raise RuntimeError(log)
if __name__=='__main__':
    n=int(sys.argv[1])
    assert 1<=n<=6 and len(set(sys.argv[2:]))==len(sys.argv[2:])
    with concurrent.futures.ThreadPoolExecutor(n) as pool:
        list(pool.map(launch,sys.argv[2:]))
