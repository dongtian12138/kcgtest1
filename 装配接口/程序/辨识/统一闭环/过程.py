"""Compact read-only progress report. Never count a release until all
physical and replay evidence has been recorded."""
from pathlib import Path
import datetime,math,os,csv,json,sys,shutil,time
from 支点 import read,BASE
def rows(f):
    if not f.exists():return []
    with f.open()as g:return [k for k in csv.DictReader(g)if None not in k.values()]
def tail(p):
    if not p.exists():return None
    with p.open('rb')as f:
        f.seek(max(0,p.stat().st_size-32768));b=f.read().decode('utf8','replace').splitlines()
    return next((r.split(',')for r in reversed(b[:-1]) if len(r.split(','))>=12 and r[:1].isdigit()),None)
def monitor(U,v):
    root=U/v;doc=BASE.parent/v;plan=read(doc/'统一登记.json')
    print(datetime.datetime.now().isoformat(timespec='seconds'),'available',round(shutil.disk_usage(root).free/2**30,2),'GiB')
    for b in plan['cases']:
        tag=b['tag'];p=root/'新策略/联试整程/整程'/tag;g=doc/'地面';s=g/'整程'/(tag+'.json')
        if not p.exists():
            print(tag,'waiting');continue
        records=root/(tag+'.resource.jsonl')
        wall=0.
        if records.exists():
            with records.open()as fp:
                for line in fp:
                    try:wall=json.loads(line)['elapsed']
                    except ValueError:pass
        status='running';angles='';label='';power=''
        r=p/'finish';curve=r/'trajectory.csv';last=tail(curve)
        if last:
            status=f"{last[1]}.{last[2]} t={int(float(last[0]))}s z={-float(last[6]):.4f}"
            marks=rows(r/'trajectory.csv.regrasp')
            angles=''.join('Y'if k['release']=='1'else 'V'if k['views']=='0'else 'w'if k['work']=='1'else '-'for k in marks)
            q=rows(r/'trajectory.csv.qualification');a=rows(r/'trajectory.csv.forces')
            if a:label=f"{sum(x['act']=='6'for x in a)} turns, seat={float(a[-1]['min_stop']):.2f}, events={len(rows(r/'trajectory.csv.events'))}"
            if q:power=f"{max(float(q[-1][k])for k in ['approach_peak_Nm','pulse_peak_Nm']):.3f}"
        elif (p/'start/entry.csv').exists():
            row=tail(p/'start/entry.csv');status='entry' if not row else f'entry {row[0]}s {row[4]}'
        else:status='pickup'
        if (p/'result.json').exists():
            raw=read(p/'result.json');status='record '+raw['outcome']
        if s.is_file():
            t=read(s);status=f"verified {t['mechanical_observation']} peak={max(t['forces']['峰N']):.2f}"
            h=g/'离手保持'/(tag+'.json')
            if h.exists():
                q=read(h);label=f"60s={q['observed']} low={q['windows'][-1]['low_stop_N']:.3f}"
        print(tag,round(wall/60,1),'min',status,label,angles,power)
if __name__=='__main__':monitor(Path(sys.argv[1]),sys.argv[2])
