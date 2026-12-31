"""Isolate the owned simulation process group, leaving 300 GiB and RAM
for the workstation. This monitor can only stop its own child process."""
from pathlib import Path
import sys,os,subprocess as sp,shutil,time,datetime,signal,json
here=Path(__file__).resolve().parent
def available():
    t=Path('/proc/meminfo').read_text().splitlines()
    return int(next(x for x in t if x.startswith('MemAvailable:')).split()[1])/(1024**2)
def run(z,v,L,tag):
    exp=z/'新策略/同版地面'/v
    f=exp/(tag+'.resource.jsonl');minimum=300;clock=time.monotonic()
    assert shutil.disk_usage(exp).free>308*2**30 and available()>7
    with f.open('x')as stream:
        proc=sp.Popen([sys.executable,'-Bu',here/'整程入口.py',z,v,L,tag],start_new_session=True)
        low=0
        try:
            while proc.poll()is None:
                free=shutil.disk_usage(exp).free/2**30;mem=available()
                low=low+1 if mem<5. else 0
                stream.write(json.dumps(dict(elapsed=time.monotonic()-clock,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),disk=free,memory=mem))+'\n');stream.flush()
                if free<minimum+3 or low>1:
                    raise OSError('disk or memory reserve')
                try:proc.wait(timeout=20 if free>307 else 3)
                except sp.TimeoutExpired:pass
        finally:
            if proc.poll()is None:
                os.killpg(proc.pid,signal.SIGTERM)
                proc.wait()
    if proc.returncode:raise SystemExit(proc.returncode)
if __name__=='__main__':assert __debug__;run(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]),sys.argv[4])
