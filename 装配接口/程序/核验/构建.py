"""Create offline comparison from completed simulations, never invent missing outcomes."""
from pathlib import Path
import numpy as np,sys,json,csv,hashlib,argparse
program=Path(__file__).resolve().parent;root=program.parents[1]
V=root/'验证';H=root.parent/'J599-R2'
def read(p):return json.loads(p.read_text())
def csvrows(p):
    with p.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def plots(version='静摩擦',test=None):
    bundle={};ref=None
    keys=['A','B','C','TE'] if not test else ['A','B'] if test=='d1362' else ['A']
    properties={}
    for key in keys:
        if key=='TE' and version=='双面':folder=V/'三维旋转';label=key
        elif key=='TE':folder=V/version/'三维旋转';label='TE_切向弹性'
        elif version=='双面':
            folder=V/'三维旋转';label=key+'_双侧'
            if key=='C':folder=folder/'分离复核'
        else:
            folder=V/version/'三维旋转';label=key+'_双侧_切向弹性'
        if test:folder=V/version/'方向核查'/test
        details=read(folder/(label+'.json'))
        speed=details['speed_rad_s']
        properties[key]=[speed,details['stiffness_Nm_rad'],details['damping_Nms_rad']]
        lines=csvrows(folder/(label+'.csv'))
        for ix,direction in enumerate(('tighten','loosen')):
            row,=[x for x in lines if x['direction']==direction and int(x['hz'])==30720]
            assert int(row['line_warnings'])==0
            refdirection=1-2*ix
            full=folder/(label+'_'+direction+'.csv')
            a=np.loadtxt(full,skiprows=1,delimiter=',')
            t0=.04+1.8*np.pi/34/speed;t1=.04+9.8*np.pi/34/speed
            a=a[(a[:,0]>=t0)&(a[:,0]<t1)]
            tm=1000.*(a[:,0]-t0)
            if ref is None:ref=tm.copy()
            assert abs(len(a)-1920*(t1-t0))<2 and np.max(abs(tm-ref))<.0001 and (np.diff(tm)>0).all()
            values=np.c_[a[:,4]*refdirection,a[:,5]*refdirection,a[:,1],np.degrees((a[:,3]-a[0,3])*refdirection)]
            slow=np.abs(values[:,0])<.05*speed
            edges=np.diff(np.r_[False,slow,False].astype(int))
            intervals=[[int(i),int(j)]for i,j in zip(np.where(edges==1)[0],np.where(edges==-1)[0])if (j-i)/1920>=.01]
            item=dict(curve=values.round(6).tolist(),pauses=intervals,dwells=int(row['long_dwells']),
             longms=float(row['longest_ms']),span=float(row['torque_span_Nm']),travel=float(row['actual_travel_deg']),
             depth=float(row['initial_D_mm']),sha=hashlib.sha256(full.read_bytes()).hexdigest())
            assert len(intervals)==item['dwells'],(key,direction,len(intervals),item['dwells'])
            bundle.setdefault(key,[]).append(item)
    if 'B'in bundle:
        assert bundle['A']==bundle['B']
        del bundle['B']
    return dict(lines=bundle,time=ref.round(6).tolist(),drive=properties)
def group(version):
    cases=csvrows(V/'八例/新旧对照.csv');values=[]
    for rec in cases:
        c=rec['case'];row=dict(id=c,old=rec['M2_end_status'])
        for key in ['TE','C']:
            folder=(V if key=='TE' and version=='双面' else V/version)/'八例'/key/c
            if not (folder/'原判.json').exists():return []
            a=read(folder/'原判.json')
            assert c==a['case'] and a['model']==key
            held=a['hold_min_stop_N'] is not None
            row[key]=dict(status=a['outcome'],reason=a['reason'],D=a['depth_mm'],gap=a['gap_mm'],
              hold=a['hold_min_stop_N'],pairs=a['hold_loaded_pairs'],cover=a['covered_projection_mm'],withdrawn=a['withdrawn'],
              N=[a[f'normal_{p}_N']for p in (1,2,3)],F=[a[f'resultant_{p}_N']for p in (1,2,3)],
              steps=a['raw_steps'],turn=a['net_deg'],hand=a['handoff_mm'],digest=a['file_sha256'])
            if version=='静摩擦' and a['outcome']=='STOP_ROTATION':
                extra=read(V/version/'中止'/(a['key']+'.json'))
                assert not extra['final_hold_record'] and extra['stop']==a['outcome']
                row[key].update(hand=extra['handoff_depth_mm'],turn=extra['observed_net_deg'],attempts=extra['executed_turn_actions'],last=extra['last_depth_mm'])
            assert held or (a['outcome'].startswith('STOP_')and a['withdrawn']is None)
        values.append(row)
    assert len(values)==8
    return values
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--version',choices=['双面','静摩擦'],default='静摩擦')
    p.add_argument('--preview',action='store_true')
    p.add_argument('--turns-only',type=Path)
    o=p.parse_args();data=plots(o.version)
    data['alternates']={k:plots(o.version,k)for k in ['d1362','low','high','light']}if o.version=='静摩擦'else {}
    data.update(cases=[] if o.turns_only else group(o.version),version=o.version)
    if not data['cases'] and not (o.preview or o.turns_only):raise ValueError('incomplete runs')
    outfile=root/'接触与装配核验.html' if not o.preview else root/'构建/试览/接触与装配核验.html'
    if o.turns_only:outfile=o.turns_only.resolve()
    outfile.parent.mkdir(exist_ok=True,parents=True)
    text=(program/'模板.html').read_text()
    if o.turns_only:
        text=text.replace('再看三指从托盘取件到撤手，金属止口有没有一直承载。','这里比较中段操作，两向都未抵到金属止口。')
        text=text.replace('模型选择只影响正反转曲线。三指表同时比较两种装齐接触件的连接器，沿用基线 4 的完整评分。','运动和扭矩是仿真值。未测量手持样件的实际阻矩。')
    assert text.count('__RECORDS__')==1
    outfile.write_text(text.replace('__RECORDS__',json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))))
    print('loaded samples',len(data['time']),'cases',len(data['cases']),'bytes',outfile.stat().st_size)
