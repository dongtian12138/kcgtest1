"""Read-only release audit. A passing audit says the records match, not that assembly passed."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import argparse,base64,csv,gzip,json,math,os,re,struct,subprocess as sp,sys
if not __debug__:raise SystemExit('run without -O: verification uses assertions')
ad=Path(__file__).resolve().parents[1];root=ad.parent
V=ad/'验证';W=V/'静摩擦'
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    h=sha256()
    with p.open('rb')as f:
        for x in iter(lambda:f.read(1<<20),b''):h.update(x)
    return h.hexdigest()
def csvrows(p):
    with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def close(a,b,tol=1.e-6):
    if not (math.isfinite(a)and math.isfinite(b) and abs(a-b)<=tol):raise ValueError((a,b,tol))
def files():
    m=root/'SHA256SUMS.txt'
    if m.exists():
        seen=set()
        for line in m.read_text(encoding='utf-8').splitlines():
            h,k=line.split('  ',1);p=(root/k).resolve()
            assert p.is_relative_to(root)and p.is_file()and p not in seen,k
            assert sha(p)==h,k
            seen.add(p)
        assert ad/'模型/双槽22D.npz'in seen and root/'打开模型.html'in seen and root/'SOURCE.txt'in seen
        print('SHA256',len(seen),'files')
    assert len(csvrows(V/'原件索引.csv'))==12
    cl=load(V/'双槽表.json')
    assert cl['sha256']==sha(ad/'模型/双槽22D.npz')and cl['points']==177008
    assert cl['contact']['count']==128 and cl['contact']['size']=='22D'
    assert len((root/'J599-R2/J599_模型说明与验证.pdf').read_bytes())>100000
    for k in ['A','C','TE']:
        d=load(V/('导向_'+k+('_30'if k=='C'else'_24')+'.json'))
        assert len(d['holes'])==4 and all(r['free'] for r in d['holes'])
        assert all(r['ok']for r in d['poses'])
    sat=load(V/'三维旋转/分离证据.json')
    assert sat['random_total']==sat['strict_separations']+sat['intersections']==800
    assert sat['wrong_clearances']==0 and all(r['exact']['separation_mm']>0 for r in sat['records'])
def static():
    j=load(V/'双面/切向静置.json');t=load(W/'静置/TE_静摩擦.json')
    for x in [j,t]:
        assert x.get('steps',x.get('reg_samples'))==1920*600 and not x['warnings']
        assert x['change_last_half_deg']<1.e-6
        assert x.get('restored_state_identical',x.get('checkpoint_reproduced')) and x['checkpoint_samples']>0
    assert abs(j['equilibrium_error_Nmm'])<1.e-6
    data=load(V/'双面/双侧_切向弹性齿谷.json')['rows']
    assert len(data)==25
    for x in data:
        if x['ramp_Nm_s']:
            assert x['ramp_Nm_s']*x['onset_Nm']>0
            assert abs(x['analytic_Nm']-x['onset_Nm'])<.002
        else:assert x['max_no_drive_rad']<1.e-6
    print('rest and breakaway: 2 x 600 s, 25 J599 trials')
def turns():
    tag=['A_双侧_切向弹性','B_双侧_切向弹性','C_双侧_切向弹性','TE_切向弹性']
    plane=W/'三维旋转';summary={}
    for item in tag:
        info=load(plane/(item+'.json'));rows=csvrows(plane/(item+'.csv'))
        assert info['nq']==9 and not info.get('stopped',[])
        seen=set()
        for q in rows:
            k=(int(q['hz']),q['direction']);assert k not in seen
            seen.add(k)
            assert float(q['cap_N'])==0 and int(q['line_warnings'])==0
            assert float(q['deepest_intersection_um'])<=20
            assert int(q['max_contact_pairs'])==(0 if item[0]in 'AB'else 128)
        selected=[]
        for side in ('tighten','loosen'):
            q,=[a for a in rows if int(a['hz'])==30720 and a['direction']==side]
            count=int(q['long_dwells']);selected.append(count)
            records=csvrows(plane/(item+'_'+side+'.csv'))
            assert len(records)>1000
            assert all(float(a['t_s'])<float(b['t_s'])for a,b in zip(records,records[1:]))
            if item[0]in 'AB':
                assert all(float(b['clip_N'])==0 for b in records)
                assert len(rows)==6 and all(int(b['long_dwells'])==(0 if b['direction']=='tighten'else 8) for b in rows)
        summary[item.split('_')[0]]=selected
    for k in ['tighten','loosen']:
        assert sha(plane/(tag[0]+'_'+k+'.csv'))==sha(plane/(tag[1]+'_'+k+'.csv'))
    print('long dwells, tighten / loosen, 30720 Hz',summary)
    return summary
def stage():
    folder=W/'八例';s=load(folder/'汇总.json')
    rows=csvrows(folder/'新旧对照.csv')
    assert len(rows)==8 and len({v['case'] for v in rows})==8 and s['case_count']==8
    base=load(V/'八例/C/原始输入核查.json')
    checkrows=load(folder/'C/原始输入核查.json')
    assert checkrows==base==load(folder/'TE/原始输入核查.json')
    assert Counter(r['M2_end_status']for r in rows)==s['M2_original']
    assert all(a['sub']==4 and a['unchanged_controller_files']>=15 for a in base)
    for model in ('C','TE'):
        outcomes=Counter()
        for r in rows:
            f=folder/model/r['case'];q=load(f/'原判.json')
            assert q['case']==r['case']and model==q['model'] and q['outcome']==r[model+'_outcome']
            outcomes[q['outcome']]+=1
            if q['outcome'].startswith('STOP_'):
                assert q['withdrawn']is None and q['hold_min_stop_N']is None
                t=load(f/'终止.json');assert t['result']['outcome']==q['outcome'];u=t['load']
            else:
                evidence=load(f/q['key']/'证据.json');u=evidence['load_record'];end=evidence['summary']
                assert evidence['controller_same']and end['status']==q['outcome']
                assert end['hold_s']==3. and end['metal_pair_count']==128
                close(end['end_mm']+q['gap_mm'],15.0114)
                assert end['withdrawn']==q['withdrawn'] and end['hold_min_shoulder_N']==q['hold_min_stop_N']
                if q['outcome']=='SEATED_AND_LOADED':
                    assert q['hold_min_stop_N']>0 and q['withdrawn']and end['held_min_pairs']==128
            assert u['evidence_sha']==q['file_sha256']and u['measured_steps']==q['raw_steps']
            assert u['measured_steps']==sum(o['steps']for o in u['stages'].values())
            close(max(u['maxima_N']),float(r[model+'_max_normal_N']))
        assert outcomes==s[model]['original_outcomes']
        print('B4',model,dict(outcomes),'warnings',s[model]['solver_warning_mentions'],'outside',s[model]['out_of_table'])
    return rows
def replay():
    s=(ad/'三指地面回放.html').read_text(encoding='utf-8')
    def field(k):return s.split('id="'+k+'">',1)[1].split('</script>',1)[0]
    c=json.loads(field('meta'))['cases'];raw=gzip.decompress(base64.b64decode(field('bin'),validate=True))
    assert len(c)==6 and [x['id']for x in c]==['C','TE','A','B','A','B']
    assert [x['G']for x in c]==[1.,1.,1.,1.,.6,.6]
    for trial in c:
        doc=load(W/'地面'/trial['run_name']/'证据.json')
        assert doc['receipt']['result.json']==trial['record'] and doc['summary']['status']==trial['result']
        assert doc['load_record']['stages']['finish']['file_sha256']==trial['sensor']
        close(doc['summary']['end_mm'],trial['mm'])
        close(doc['summary']['hold_min_shoulder_N'],trial['min_force'])
        assert doc['summary']['total_steps']==trial['steps']
        off,n=trial['trace'];assert n==8*trial['n']
        x=struct.iter_unpack('<8f',raw[off:off+4*n]);prev=-1.;peak=[0.,0.,0.]
        for t,depth,spin,gap,a,b,c3,T in x:
            assert t>prev;prev=t
            close(depth+gap,15.0114,1.e-4)
            for i,v in enumerate([a,b,c3]):peak[i]=max(peak[i],v)
        for i,event in enumerate(trial['events']):
            high=doc['load_record']['maxima_N'][i]
            close(high,peak[i],.0001);close(high,event['force'][i])
            assert event['candidates'] and event['lead']==i and len(event['q'])==18*7
            close(event['t']-event['start_s'],1./7680,1.e-8)
        assert len(trial['events'])==3
        pos,m=trial['x'];assert m==18*7*trial['n']
        h=sha256();last=[0]*126
        for row in struct.iter_unpack('<126I',raw[pos:pos+4*m]):
            last=[a^b for a,b in zip(last,row)]
            h.update(struct.pack('<126I',*last))
        h.update(raw[off:off+4*n]);assert h.hexdigest()==trial['packed_record']
    print('replay: all six pose/force streams and 18 simultaneous peak frames matched')
def page(summary,rows):
    s=(ad/'接触与装配核验.html').read_text(encoding='utf-8')
    a=json.loads(s.split('<script id="records" type="application/json">',1)[1].split('</script>',1)[0])
    assert a['version']=='静摩擦'and len(a['cases'])==8
    for k in ('A','C','TE'):
        assert [q['dwells']for q in a['lines'][k]]==summary[k]
        assert all(len(q['curve'])==len(a['time'])for q in a['lines'][k])
    for record,row in zip(a['cases'],rows):
        assert record['id']==row['case'] and record['old']==row['M2_end_status']
        for k in ('C','TE'):
            ref=load(W/'八例'/k/record['id']/'原判.json')
            assert record[k]['digest']==ref['file_sha256']and record[k]['status']==ref['outcome']
            assert record[k]['gap']==ref['gap_mm'] and record[k]['N']==[ref[f'normal_{j}_N']for j in (1,2,3)]
    for k in ('入口','回放','核验页'):
        d=load(V/(k+'.json'))
        if isinstance(d,dict):assert not d.get('errors') and not d.get('network') and not d.get('requests')
    print('viewer evidence checked')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--motion',action='store_true',help='Also rebuild and exercise both independent coaxial kernels')
    p.add_argument('--component-only',action='store_true',help='Omit full-arm records and replay')
    args=p.parse_args()
    for folder in ('J599-R2','TE-D38999-J35-M3'):
        f=root/folder/'模型/自检.py'
        sp.run([sys.executable,'-B',str(f)]+(['--motion']if args.motion else []),cwd=f.parent,check=True)
    files();static();summary=turns()
    if not args.component_only:
        rows=stage();replay();page(summary,rows)
    print('PASS: file and evidence checks. Refer to recorded assembly outcomes.')
