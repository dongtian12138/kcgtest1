"""Verify mating dimensions and contact IDs against the transcribed source table.
This tests the engineering data, not qualification of a manufactured connector."""
from pathlib import Path
import csv,hashlib,json,math,re,sys,argparse
import numpy as np
root=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text())
def table(p,r):
 with p.open('w',encoding='utf-8-sig',newline='')as f:
    w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
def main(dest):
 dest.mkdir(parents=True,exist_ok=True)
 d=root/'模型';s=read(d/'spec.json');h=s['shell'];t=s['thread'];c=s['contact']
 assert t['starts']==3 and abs(t['lead']-3*t['pitch'])<1.e-10
 vals=[]
 def call(name,x,lo,hi,source):
    vals.append(dict(parameter=name,value=x,min_reference=lo,max_reference=hi,source=source,in_range=bool(lo-1e-9<=x<=hi+1e-9)))
 def rng(label,v,x,y,page):call(label,v,x,y,'MIL-DTL-38999M Fig.3 p.'+str(page))
 rng('plug_shoulder',h['shoulder'],15.01,15.09,84)
 rng('socket_seal_start',h['seal_initial'],14.50,14.73,86)
 rng('socket_face',c['socket_face'],.64,.94,86)
 rng('pin_P',h['shoulder']-c['pin_z'],5.11,6.15,88)
 rng('pin_insert_S',h['shoulder']-c['lip_c'],.24,.65,88)
 rng('interfacial_seal',h['shoulder']-c['lip_a'],1.60,1.93,84)
 rng('bore_H',2*h['Rsocket'],35.84,35.99,87)
 rng('keyway_J',2*h['Rslot'],37.92,38.20,87)
 rng('plug_W',2*h['Rguide'],35.61,35.77,88)
 rng('over_keys_V',2*h['Roverkey'],37.57,37.85,88)
 for n,i,tag,interval in [('external',89,'BB',[(1.533,1.551),(1.579,1.589),(1.611,1.623)]),('internal',90,'DD',[(1.565,1.577),(1.591,1.603),(1.629,1.649)])]:
    for j,(a,b)in enumerate(interval):
        name=['minor','pitch','major'][j]
        assert t[tag+'_in'][name]==[a,b]
        rng(tag+'_'+name,2*t[n+'_radius'][j],a*25.4,b*25.4,i)
 rng('P',t['pitch'],.1*25.4,.1*25.4,89)
 rng('L',t['lead'],.3*25.4,.3*25.4,90)
 for field,dim,lo,hi in [('flange_S',h['flange_width'],45.7,46.3),('slot_P',h['flange_slot_width'],3.71,4.11),('slot_PP',h['flange_slot_total'],5.95,6.35),
     ('hole_R1',max(h['flange_hole_pitch']),38.1,38.1),('hole_R2',min(h['flange_hole_pitch']),34.93,34.93),('front_V',h['flange_end']-h['flange_thickness'],18.82,20.07),('thickness_W',h['flange_thickness'],2.1,3.2),('length_Z',h['socket_length'],0,31.5)]:
    call(field,dim,lo,hi,'MIL-DTL-38999/20G Fig.1 pp.2–3')
 call('tail_teeth',h['rear_teeth'],44,44,'MIL-DTL-38999M Fig.10 p.121')
 call('rear_pitch',h['rear_pitch'],1,1,'MIL-DTL-38999M Fig.10 p.121')
 call('pin_d',c['pin_d'],.0295*25.4,.0305*25.4,'Glenair M39029/58-360 p.2')
 call('cup_OD',c['cup_od'],.060*25.4,.062*25.4,'Glenair M39029/56-348 p.2')
 call('grip_d',2*h['ring_out'],48.,48.,'闽航同壳参考图，名义尺寸')
 call('plug_length',h['plug_length'],31.,31.,'闽航同壳参考图，名义尺寸')
 call('plug_length_comparison',h['plug_length'],0,30.99,'Glenair /26 另厂对照上限')
 assert [r['parameter']for r in vals if not r['in_range']]==['plug_length_comparison']
 table(dest/'接口逐项.csv',vals)
 axes=np.loadtxt(d/'contacts.csv',delimiter=',',skiprows=1)
 ab=read(root/'验证/来源/图9坐标.json');a=np.array([ab[str(i)]['inch']for i in range(1,129)])*25.4
 np.testing.assert_allclose(axes[:,1:3],a,rtol=0,atol=1.e-8)
 np.testing.assert_allclose(axes[:,3:5],a*[-1.,1.],rtol=0,atol=1.e-8)
 assert np.array_equal(axes[:,0],np.arange(1.,129.))
 assert len(np.unique(a,axis=0))==128
 length=np.linalg.norm(a[:,None]-a[None],axis=2);minimum=float(np.min(length[length>0]))
 assert minimum>c['cup_od']
 marks=read(d/'parts.json')+read(d/'备选/插针.json')+read(d/'备选/插孔.json')
 for p in marks:
    if len(p['xyz'])==128:np.testing.assert_allclose(np.array(p['xyz'])[:,:2],axes[:,3:5],rtol=0,atol=1e-8)
 assert h['N_angles_deg']==[0,80,142,196,293] and s['observation']['sample_state']=='A'
 # Independent pitch-diameter extremes yield an envelope, not a probability.
 # Maxima and minima need not both be realized by valid, same-lot threads.
 lead=t['lead']
 b=lambda d: d/math.tan(math.pi/3)
 nom=b(2*(t['internal_radius'][1]-t['external_radius'][1]))
 low=b(25.4*(1.591-1.589));high=b(25.4*(1.603-1.579))
 assert low<=nom<=high
 J=s['ratchet'];nomplay=h['ring_free_travel']
 x=dict(reference_match_count=sum(r['in_range']for r in vals),cross_brand_discrepancies=[r for r in vals if not r['in_range']],max_coordinate_difference_mm=np.max(abs(axes[:,1:3]-a)),
        minimum_center_distance_mm=minimum,contacts=128,number_starts=t['starts'],play_mm=nomplay,flank_nom_mm=nom,flank_range_mm=[low,high],
        free_angle_ideal_deg=360*(nomplay+nom)/lead,fixed_flank_play_sweep_deg=[360*(e+nom)/lead for e in [1.,1.08]],
        worst_independent_stack_deg=[360*(1.+low)/lead,360*(1.08+high)/lead],
        cam_top_min_play_mm=nomplay-J['height'],angular_load_pitch_deg=360./J['count'],screw_index_deg=360./t['starts'],
        phase_shift_for_next_thread_start=(360./t['starts'])%(360./J['count']),
        nominal_radial_passage_mm=t['internal_radius'][0]-h['collar_r'][0],min_reference_thread_passage_mm=1.565*12.7-h['collar_r'][0],
        rear_lip_assembly_clearance_mm=h['nut_lip_r']-h['collar_r'][1],isolated_plateau_play_deg=nomplay*360/lead,
        flank_only_deg=nom*360/lead,script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 (dest/'接口核验.json').write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,default=float)+'\n');print('checked',len(vals),minimum,x['free_angle_ideal_deg'],x['worst_independent_stack_deg'])
if __name__=='__main__':
 if not __debug__:raise RuntimeError('requires assertions')
 p=argparse.ArgumentParser();p.add_argument('--dest',required=True,type=Path);main(p.parse_args().dest)
