#!/usr/bin/env python3
"""Validate exact D sources, recorded summaries and optional local dependencies."""
import json,sys,subprocess as sp,csv,math,tempfile,hashlib
from pathlib import Path
sys.dont_write_bytecode=True
from assets import CASES,ROOT,INDEX,digest,inventory
def need(pass_,where):
    if not pass_:raise RuntimeError('检查未通过 '+str(where))
def read(p):return json.loads(p.read_text())
def table(p):
    with p.open(encoding='utf-8-sig')as h:return list(csv.DictReader(h))
def main():
    a=ROOT/'assembly'
    spec=read(ROOT/'baseline.json')
    need(digest(a/'sources.sha256')=='21474fea6650a4da526797ad42b80d3537c8d06f2fb0d2b93f888715dd80d2b6','D sources')
    for row in (a/'sources.sha256').read_text().splitlines():
        sig,k=row.split('  ',1);need(digest(a/k)==sig,k)
    need(digest(a/'finish/socket.bin')==spec['mesh'],'M2')
    data=inventory();results=table(ROOT/'results/cases.csv')
    need(len(results)==8 and set(data)==set(spec['cases'])=={x['工况']for x in results},'cases')
    passed=0
    for n in CASES:
        p=ROOT/'results/选例'/n;sig=read(p/'manifest.json')
        need(digest(p/'manifest.json')==CASES[n]['manifest_sha256'],n)
        for k in ('input.json','result.json','finish/request.json','finish/trajectory.csv.policy','finish/phases.csv','summary.md','timing.json','clearance.json'):
            need(sig[k]==digest(p/k)==data[n][k][1],n+k)
        i,r,q=(read(p/x)for x in ('input.json','result.json','finish/request.json'))
        s=read(p/'sampling.json')
        need(all(digest(a/k)==v for k,v in i['source'].items()),n+' source')
        need(i['policy']==q['policy']=='D'and q['sub']==i['sub']==4 and q['insert']==15 and q['model']==spec['mesh'],n+' config')
        need(q['initial']==spec['cases'][n]['initial']==sig['start/carry.npz'],n+' entry')
        need(not any(i[k]for k in ('reuse','parent','from_grasp','branch','entry_only','pickup_only')),n+' tray')
        code=next(z for z in results if z['工况']==n)
        need(CASES[n]['outcome']==s['outcome']==r['outcome']==code['分类'],n+' outcome')
        need(s['effective_time_constant_ms']==.4 and abs(s['integration_hz']-7680.)<.0001,n+' integration')
        need(r['hold']['steps']==23040 and r['hold']['hand_contact_steps']==0 and math.isclose(float(code['末窗止口最低_N']),r['hold']['stop_normal_sum_N'][0]),n+' hold')
        need((r['outcome']=='SEATED_AND_LOADED')==(all(r['checks'].values())and r['seat_force_all_hold']),n+' score')
        passed+=r['outcome']=='SEATED_AND_LOADED'
    need(passed==7 and len(table(ROOT/'results/turns.csv'))==100,'counts')
    with tempfile.TemporaryDirectory()as d:
        path=Path(d)/'test_reverse'
        sp.run(['g++','-std=c++17','-O3','-ffp-contract=off','-I'+str(a/'finish'),str(ROOT/'scripts/test_reverse.cpp'),'-o',str(path)],check=True)
        sp.run([str(path)],check=True)
    print('D · 8 cases, 100 rotation segments, 7 complete assemblies. Sources, M2 and references verified.')
if __name__=='__main__':main()
