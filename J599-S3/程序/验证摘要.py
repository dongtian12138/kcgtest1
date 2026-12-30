"""Repeatable checks. No force or geometry estimate is labeled as a measurement."""
import json,hashlib,csv,sys,math,argparse,struct,zipfile
from pathlib import Path
root=Path(__file__).resolve().parents[1];data=root/'模型';V=root/'验证';R=V/'旋松'
def sha(f):
    with f.open('rb')as q:return hashlib.file_digest(q,'sha256').hexdigest()
def read(f):return json.loads(f.read_text())
def expect(x,description):
    if not x:raise ValueError(description)
def design():
    spec=read(data/'spec.json');photo=read(root/'样件记录.json')['observation'];source=read(V/'参数来源.json')
    expect(spec['observation']==photo and source['input_sha256']==sha(root/'样件记录.json'),'observation')
    expect(spec['ratchet']['count']*photo['turns_approx']==photo['reverse_catches'],'model order')
    expect(spec['shell']['rear_teeth']==44 and spec['shell']['grip']['sectors']==8,'rear collar or grip misidentified')
    expect(spec['thread']['starts']==3 and math.isclose(spec['thread']['lead'],7.62),'lead')
    expect(len(list(csv.reader((data/'contacts.csv').open())))==129,'positions')
    m=read(data/'mass.json')
    for source in ['parts.json','备选/插孔.json','备选/插针.json']:
        for part in read(data/source):
            expect((data/part['file']).is_file(),part['file'])
    step={**read(V/'几何/总图回读.json'),**read(V/'几何/满针总图回读.json')}
    glb=read(V/'几何/glTF.json')
    items={}
    for code,suffix,n,contact in zip('ABC',('','_socket_metal','_full'),(441,953,1081),(0,0,128)):
        name='J599_pair'+suffix;st=step[name];g=glb[name]
        fc=read(V/'几何'/('FreeCAD回读'+suffix+'.json'))
        expect(st['valid']and fc['valid']and st['solids']==fc['solids']==n and abs(st['rel_error'])<1.e-6,name)
        f=data/'CAD'/(name+'.step');u=data/'CAD'/(name+'.FCStd');p=data/'交换'/(name+'.glb')
        with f.open('rb')as stream:
            expect(stream.readline().startswith(b'ISO-10303-21'),name)
            stream.seek(-75,2);expect(stream.read().rstrip().endswith(b'END-ISO-10303-21;'),name)
        with zipfile.ZipFile(u)as z:expect(z.testzip()is None and 'Document.xml' in z.namelist(),name)
        with p.open('rb')as stream:
            signature,version,nb,sz,_=struct.unpack('<4sIIII',stream.read(20));doc=json.loads(stream.read(sz))
        expect(signature==b'glTF'and version==2 and nb==p.stat().st_size==g['file_bytes']and not g['errors']and not g['warnings'],name)
        nodes=[x['extras']['geometry']for x in doc['nodes']if 'mesh'in x and 'geometry'in x['extras']]
        expect(nodes.count('P26_pin')==contact==g['pins'] and nodes.count('S20_hood')==(128 if code!='A'else 0),name)
        expect(m['variants'][code]['engaged_pairs']==contact,name)
        items[code]=dict(solids=n,pins=contact,sockets=nodes.count('S20_hood'),files={x.name:sha(x)for x in (f,u,p)})
    mech=read(V/'机构/端齿全周期.json');checks=read(V/'机构/防松件求交.json')
    expect(mech['pitch_deg']==120 and abs(mech['min_tooth_gap_mm'])<1.e-9 and mech['min_wave_travel_to_flat_mm']>0,'effective face clearance')
    expect(len(checks)==21 and sum(q['positive_control']for q in checks)==2,'mechanism probes')
    for q in checks:expect(q['mm3']>1.e-4 if q['positive_control'] else q['mm3']<1.e-6,'interference '+q['pose'])
    scene=read(V/'几何/Blender回读.json')
    expect(scene['pin_count']==128 and not scene['external_file_dependencies'] and abs(scene['scale_m']-.001)<1.e-8,'Blender scene')
    expect((data/'CAD/J599_S3.blend').stat().st_size>1000000,'Blender file')
    return items
def summary():
    rows=[];series={};groups={'resolution':5,'controls':4,'dense':2,'clock':21,'boundary':22,'material':21}
    # 5+4+2+21+22+21=75 rows for each instrumented assembly.
    for code in 'ABC':
        nominal=read(R/'resolution'/f'{code}_S3_512000.json')
        series[code]={}
        for group,count in groups.items():
            trials=sorted((R/group).glob(code+'_*.json'))
            expect(len(trials)==count,(code,group,len(trials)))
            ok=pair=other=aborted=0
            for trial in trials:
                q=read(trial)
                if q.get('error'):
                    aborted+=1
                    rows.append(dict(case=code,group=group,name=trial.stem,error=q['error']))
                    continue
                expect(q['case']==code and q['states_finite'],trial.name)
                a=q['tighten']['n'];b=q['loosen']['n'];complete=q['cycle_ok']
                ok+=int(complete);pair+=int(complete and a==0 and b==3);other+=int(not complete)
                if complete:
                    expect(q['hold_min_shoulder_N']>0 and q['hold_moment_Nm']==0. and q['end_clear']and q['last_pairs']==0,trial.name)
                    expect(q['hold_pairs']==(128 if code=='C'else 0),trial.name)
                if group in ('resolution','controls','dense'):expect(q['input_sha256']==nominal['input_sha256'],trial.name)
                between=[event for event in q['loosen']['events']if event['kind']=='行程中']
                if group=='resolution':
                    expect(complete and a==0 and b==3,trial.name)
                    expect(max(abs(x-120)for x in q['loosen']['delta_deg'])<.5,trial.name)
                    if 'recorder_sha256'in q:expect(q['recorder_sha256']==sha(trial.with_suffix('.csv')),trial.name)
                if group=='controls':
                    if q['profile']=='mirror':expect(a==3 and b==0,trial.name)
                    if q['profile']in ('flat','symmetric'):expect(a==b==0,trial.name)
                row=dict(case=code,group=group,name=trial.stem,error='',profile=q['profile'],Hz=q['hz'],completed=complete,
                    rate_rad_s=q['rate_rad_s'],drive_stiffness_Nm_rad=q['drive_k_Nm_rad'],drive_damping_Nms_rad=q['damping_Nms_rad'],
                    phase_deg=q['phase_deg'],travel_rad=q['drive_excursion_rad'],variation=json.dumps(q['settings'],sort_keys=True),
                    tightening=a,loosening=b,first_three_deg=' '.join(f"{e['deg']:.5f}"for e in between[:3]),
                    turn_to_free_thread_deg=q['contact_to_clear_deg'],turn_to_exit_deg=q['angle_to_exit_deg'],
                    hold_min_N=q['hold_min_shoulder_N'],hold_pairs=q['hold_pairs'],thread_overlap_um=q['numerical_overlap_um']['thread'],
                    drive_peak_Nm=q['highest_drive_Nm'],input_digest=q['input_sha256'],motion_digest=q['post_step_omega_angle_drive_sha256'])
                rows.append(row)
            series[code][group]=dict(tests=count,complete=ok,zero_three_if_complete=pair,not_completed=other,aborted=aborted)
    return series,rows
def main(write=False):
    items=design();a,rows=summary()
    report=dict(geometry=items,experiment=a,conditions=len(rows))
    out=V/'样件审核.json'
    if write:
        out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
        with (V/'所有试算.csv').open('w',encoding='utf-8-sig')as f:
            w=csv.DictWriter(f,fieldnames=list(next(x for x in rows if not x['error'])),lineterminator='\n')
            w.writeheader();w.writerows(rows)
    else:expect(read(out)==report,'record has changed')
    print('S3',len(rows),'tests',sum(r.get('completed',False)for r in rows),'completed',flush=True)
    return report
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--write',action='store_true')
    p.add_argument('--motion',action='store_true');a=p.parse_args()
    main(a.write)
    if a.motion:
        from 整程核验 import run
        for code in 'ABC':
            base=read(R/'resolution'/f'{code}_S3_128000.json')
            check=run(code,hz=128000)
            for s in ('loosen','tighten'):
                expect(check[s]['n']==base[s]['n'],s+' count')
                for x,y in zip(check[s]['delta_deg'],base[s]['delta_deg']):
                    expect(abs(x-y)<.5,s+' spacing')
            expect(check['cycle_ok']and abs(check['hold_min_shoulder_N']-base['hold_min_shoulder_N'])<1.,'mechanics')
