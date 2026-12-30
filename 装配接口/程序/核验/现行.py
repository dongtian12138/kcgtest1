"""Assemble the pressure-corrected gage and original B4 judgments. A preview
shows missing rows as pending. A published report requires all original receipts.
"""
from pathlib import Path
import sys,os,json,csv,argparse,hashlib
src=Path(__file__).resolve().parent
root=src.parents[1];V=root/'验证';S=V/'压力'
sys.path.insert(0,str(src.parent))
from 模型核对 import sha,read,rows,per_load,boundaries,geometry,require
def rig(tag,hz):
    folder=S/'装配台架';key=f'{tag}_free_{hz}';d=read(folder/(key+'.json'))
    raw=folder/(key+'.csv');q=rows(raw)
    assert d['model']==tag and d['hz']==hz and d['dimensions']==8
    assert q and float(q[-1]['time_s'])<=d['stop_time']+1.e-6
    k=['time_s','depth_mm','setback_mm','theta_rad','omega_rad_s','drive_Nm','thread_N','stop_N','pairs','gap_mm','bore_N']
    samples=[[round(float(line[name]),p) for name,p in zip(k,[6,5,4,6,4,6,3,3,0,6,3])]for line in q]
    assert all(q1[0]<q2[0]for q1,q2 in zip(samples,samples[1:]))
    return dict(record=d,draw=samples,draw_sha=sha(raw),source=sha(folder/(key+'.json')))
def ground(tag,case,folder):
    src=folder/'八例'/tag/case
    if not (src/'原判.json').exists():return None
    q=read(src/'原判.json')
    assert q['model']==tag and q['case']==case
    if q['outcome'].startswith('STOP_'):
        x=read(src/'终止.json')
        assert q['file_sha256']==x['load']['evidence_sha']
    else:
        x=read(src/q['key']/'证据.json')
        assert q['file_sha256']==x['receipt']['result.json']
        assert x['summary']['status']==q['outcome']and x['controller_same']
    return dict(status=q['outcome'],reason=q.get('reason'),depth=q['depth_mm'],gap=q['gap_mm'],
      hold=q['hold_min_stop_N'],pairs=q['hold_loaded_pairs'],red=q['covered_projection_mm'],withdrawn=q['withdrawn'],
      N=[q[f'normal_{j}_N'] for j in [1,2,3]],net=[q[f'resultant_{j}_N']for j in [1,2,3]],
      steps=q['raw_steps'],handoff=q['handoff_mm'],turn=q['net_deg'],digest=q['file_sha256'])
def evidence(preview=False):
    specs=read(S/'八例/C/原始输入核查.json')
    assert specs==read(S/'八例/TE/原始输入核查.json') and len(specs)==8
    assert all(t['unchanged_controller_files']>=15 for t in specs)
    records=[]
    for item in specs:
        case=item['case']
        record=dict(id=case,old=item['M2_end_status'],profile=item['profile'],old_mm=item['M2_end_mm'])
        for key in ('C','TE'):
            record[key]=ground(key,case,S)
            if not preview:require(record[key],(key,case))
        records.append(record)
    per={}
    for key in ['A','B','C','TE']:
        per[key]={}
        for hz in (7680,15360,30720):
            if preview and not (S/'装配台架'/f'{key}_free_{hz}.json').is_file():continue
            per[key][str(hz)]=rig(key,hz)
        assert per[key]
    x=per_load();p=boundaries();g=geometry()
    return dict(version='压力',preview=preview,states=per,cases=records,force=x,sector=p,geometry=g,
                input_digest=sha(root/'复验/基线4输入.zip'),hand=read(root.parent/'J599-S3/验证/样件审核.json')['experiment'])
def page(preview=False):
    raw=evidence(preview)
    target=root/('构建/试览'if preview else '')
    text=(src/'现行.in').read_text()
    if preview:text=text.replace('href="../','href="../../../').replace('href="三指','href="../../三指').replace('href="打开','href="../../打开')
    out=target/'接触与装配核验.html';out.parent.mkdir(exist_ok=True,parents=True)
    text=text.replace('@@DATA@@',json.dumps(raw,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('</','<\\/'))
    out.write_text(text)
    print(out,out.stat().st_size)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--preview',action='store_true');a=ap.parse_args()
    page(a.preview)
