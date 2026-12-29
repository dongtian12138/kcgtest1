"""Re-use verified common 25-35 elements and numerical methods in a separate build.
Copies only project-generated design inputs and reference calculations. No TE vendor files.
"""
import json,sys,shutil
from pathlib import Path
here=Path(__file__).resolve().parents[1]
a=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else here.parent/'J599-R2'
def cp(path,to=None):
 origin=a/path;dest=here/(to or path)
 dest.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(origin,dest)
def source(path,to=None):
 text=(a/path).read_text().replace('from j599','from te38999').replace('import j599','import te38999')
 (here/(to or path)).write_text(text)
for k in ('spec','helix','gauge','pair','axial_pin'):cp('模型/j599/'+k+'.py','模型/te38999/'+k+'.py')
(here/'模型/te38999/__init__.py').write_text('from .spec import data,config,read_axes\n')
for k in ('几何库','牙体'):source('程序/'+k+'.py')
cp('模型/contacts.csv')
for k in ['pin.csv','pin_arm.csv','leaf_deflections.csv','seal_ring.csv']:
 cp('模型/力学/'+k)
for k in ('pin','leaf'):
 for ex in ('C.csv','info.json'):cp('模型/力学/FE/'+k+'_'+ex)
# Compatible #22D termination set explicitly selected, not measured in a vendor assembly.
d=json.loads((a/'模型/spec.json').read_text())
S=d['shell'];B=d['contact']
B.update(engaged_pairs=128)
S.update(ring_out=23.6728,ring_end=21.5138,plug_length=31.0,socket_length=31.50,flange_end=22.733,
 flange_width=46.0248,flange_thickness=3.048,flange_hole_pitch=[34.925,38.1],flange_slot_centers=[34.925,38.1],
 flange_slot_width=3.9116,flange_slot_total=6.16259,flange_clip_circle=31.75,
 key_rear=7.6454,key_widths=[2.54]+[1.3208]*4,Rslot=19.0373,Rrear=18.4531,rear_thread_length=6.2484,
 socket_rear_thread_length=5.91,rear_land=2.75,rear_end_r=17.7292,
 ring_step=5.74183,band_range=[7.67,13.85],band_outer_r=18.2245,
 band_red=[11.99,12.6746],band_blue=[13.255,15.987],anti_rotation='DEUTSCH two-row three dual leaf patent embodiment; not a claim of product-specific internals.',
 exit={'outer_r':.8255,'throat_r':.24})
for k in ('collar_z','collar_r','flange_chamfer','nut_lip_r','nut_inner_flange','socket_mark_clock_deg','ring_relief_radius','key_back_relief'):S.pop(k,None)
S['grip']=dict(nose_radius=22.1996,arcs=8,cut_width=6.35,cut_plane=22.352,
 chamfer_front=6.2484,full_diameter_from=7.2517,full_diameter_to=20.0279,
 chamfer_rear=21.0312,retainer_r=21.5011,shaft_min=19.5326,fillet_radius=.508,front_chamfer_r=22.6695,
 relief_r=21.48,flat_line_start=6.10462,finish_text='Reference surface before optional physical knurl. No unresolved knurl added as a collision tooth.')
for k in ('reference_plug_g','reference_receptacle_g'):d['material'].pop(k)
d['material']['spring_density_g_cm3']=7.8
d['version']='TE-D38999-J35-M3.1'
d['status']='Full 128-pair operating assembly. The commercial CAD is a static envelope, not a measured force model.'
d['identity']=dict(plug='D38999/26FJ35PN',plug_source='TE / DEUTSCH DTS26F25-35PN [V001]',source_designation='C-YDTS26F25-35PNV001',
 receptacle='D38999/20FJ35SN',receptacle_source='M2 archive socket_v + /20H',shell=25,insert='25-35',finish='F',key='N',
 plug_contacts_installed=128,socket_contacts_installed=128,wires_in_CAD=0,physical_measurements=False)
d.pop('assemblies')
d['ratchet']=dict(patent='US10938152B2 Fig. 1–6. Example, not production part verification.',
 count=45,rows=2,offset=.5,root=19.43,tip=19.73,angular_tip_fraction=.035,angular_root_fraction=.04,rows_s=[[15.55,17.65],[17.74,19.84]],
 spring_groups=3,blades_per_group=2,groups_deg=[0.,120.,240.],rib_deg=[60.,180.,300.],
 blade_stations=[16.10,18.29],blade_width=.84,bridge=.52,halfspan=6.30,blade_t=.22,blade_base=19.82,emboss_depth=.48,emboss_halfwidth=.88,
 modulus_MPa=193000.,poisson=.30,mu=.20,collar_radius=18.94,groove_start=19.96,groove_end=21.49,
 pocket_r=21.36,carrier_inner_r=19.99,carrier_lip_r=18.74,groove_r=18.52,rib_width=1.65)
(here/'模型/spec.json').write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n')
# Keep the terminations, face/bores, rear collets and seal ring. Build independent tails, matching metalwork and shield.
rows=[]
for name in ('parts.json','备选/插孔.json','备选/插针.json'):
 for p in json.loads((a/'模型'/name).read_text()):
    if p['name'][4:] not in ['sleeve','hood','leaf','pin','lip_full','seal_support_full','face','insert','gasket','collet','bond']:continue
    k=p['name']
    log=({'parts.json':'几何/零件','备选/插孔.json':'备选','备选/插针.json':'备选针'})[name]
    cp('验证/'+log+'/'+k+'.json','验证/几何/零件/'+k+'.json')
    path='CAD/components/'+k+'.step'
    cp('模型/'+p['file'],'模型/'+path)
    rows.append(k)
(here/'验证/来源/通用端子.json').write_text(json.dumps(rows,indent=2))
