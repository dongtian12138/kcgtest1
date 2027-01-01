"""Blender 5.2 background builder and re-reader. Triangles come from the
delivered GLB, length is mm in the scene. No online assets or external paths."""
import bpy,numpy as np,math,sys,json,time,struct,hashlib,os,argparse
from pathlib import Path
from mathutils import Matrix,Vector,Quaternion
root=Path(__file__).resolve().parents[2]
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
    for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
tags={'A':'J599 无针空座','B':'J599 无针带插孔','C':'J599 满针'}
MeshDB={}
def linear(s):
 s=s.lstrip('#');u=np.array([int(s[i:i+2],16)for i in (0,2,4)])/255.
 return tuple(np.where(u<=.04045,u/12.92,((u+.055)/1.055)**2.4))+(1.,)
def base_material(code,hexcol,met,rough,grain=False):
 m=bpy.data.materials.new(code);m.use_nodes=True;m.diffuse_color=linear(hexcol)
 m.metallic=met;m.roughness=rough
 tree=m.node_tree;n=tree.nodes;l=tree.links
 b=n.get('Principled BSDF')
 b.inputs['Base Color'].default_value=m.diffuse_color;b.inputs['Metallic'].default_value=met;b.inputs['Roughness'].default_value=rough
 if grain:
    coord=n.new('ShaderNodeTexCoord');coord.location=(-1060,-160)
    v=n.new('ShaderNodeVectorMath');v.operation='MULTIPLY';v.location=(-850,-155)
    v.inputs[1].default_value=(1.8,1.8,56.) if met>.6 else (27.,27.,27.)
    l.new(coord.outputs['Object'],v.inputs[0])
    noise=n.new('ShaderNodeTexNoise');noise.location=(-654,-162);noise.inputs['Scale'].default_value=1.42
    noise.inputs['Detail'].default_value=2.0;l.new(v.outputs[0],noise.inputs['Vector'])
    q=n.new('ShaderNodeMapRange');q.location=(-436,-110);q.inputs['To Min'].default_value=rough*.61;q.inputs['To Max'].default_value=rough*1.39
    l.new(noise.outputs['Fac'],q.inputs['Value']);l.new(q.outputs[0],b.inputs['Roughness'])
    bump=n.new('ShaderNodeBump');bump.location=(-225,-360);bump.inputs['Strength'].default_value=.20 if met>.6 else .14;bump.inputs['Distance'].default_value=.0038 if met>.6 else .007
    l.new(noise.outputs['Fac'],bump.inputs['Height']);l.new(bump.outputs[0],b.inputs['Normal'])
 return m
def materials():
 colors={
  'aluminum':('01 化学镀镍','#d1d1cc',.96,.25,True),
  'steel':('02 钢制承力件','#969fa8',.90,.30,True),
  'polymer':('03 随动黑色尾环','#252c31',.04,.37,True),
  'copper':('04 铜合金','#d1ae75',.87,.29,True),
  'gold':('05 镀金触件','#e4ac4f',.92,.225,True),
  'shield':('06 屏蔽弹片','#abb3ba',.90,.26,True),
  'insert':('07 绝缘体','#45554e',.08,.44,False),
  'socket':('08 插孔面','#263336',.015,.39,True),
  'seal':('09 弹性体','#385a4b',.00,.46,True),
  'green':('10 绿色封线体','#0d8e55',.015,.37,True),
  'face':('11 界面密封凸台','#008658',.015,.37,True),
  'blue':('12 蓝标带','#0091df',.20,.25,False),
  'red':('13 红标带','#c6272c',.10,.33,False),
  'paint':('14 示意印字','#e6eadf',.05,.45,False),
  'dark':('15 示意型号','#133244',.05,.40,False)}
 return {k:base_material(*v)for k,v in colors.items()}
def choose(name,mat):
 if name in ('P26_pin','S20_leaf','S20_sleeve'):return 'gold'
 if name.endswith('_grommet'):return 'green'
 if name=='S20_face':return 'socket'
 if name.endswith('insert')or mat=='insulator':return 'insert'
 if name.startswith('P26_lip')or name.startswith('P26_seal_support'):return 'face'
 if name.startswith('P26_shield'):return 'shield'
 if name in ('S20_blue','P26_mark'):return 'blue'
 if name=='S20_red':return 'red'
 if mat not in ('steel','aluminum','polymer','copper','seal'):raise KeyError((name,mat))
 return mat
def read_glb(k):
 path=root/'总装'/(tags[k]+'.glb')
 with path.open('rb')as f:
    key,v,size,n,t=struct.unpack('<4s4I',f.read(20));doc=json.loads(f.read(n));l,t=struct.unpack('<II',f.read(8));raw=f.read()
    assert key==b'glTF'and size==path.stat().st_size and len(raw)==l
 def buffer(i):
    a=doc['accessors'][i];b=doc['bufferViews'][a['bufferView']]
    return np.frombuffer(raw,dtype={5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']],count=a['count']*(3 if a['type']=='VEC3'else 1),offset=b.get('byteOffset',0)+a.get('byteOffset',0)).reshape(-1,3)
 for i,m in enumerate(doc['meshes']):
    nd=[x for x in doc['nodes']if x.get('mesh')==i]
    p=m['primitives'][0];a=p['attributes'];meta=nd[0]['extras']
    yield m['name'],meta,np.array([x['translation']for x in nd])*1000,(buffer(a['POSITION'])*1000).astype('f4'),buffer(p['indices']).astype('i4'),buffer(a['NORMAL']).astype('f4')
def addmesh(n,v,f,normals,mat):
 q=bpy.data.meshes.new(n)
 q.vertices.add(len(v));q.vertices.foreach_set('co',v.ravel())
 q.loops.add(f.size);q.loops.foreach_set('vertex_index',f.ravel())
 q.polygons.add(len(f));q.polygons.foreach_set('loop_start',np.arange(0,f.size,3,dtype=np.int32))
 q.update()
 if normals is not None:
    q.polygons.foreach_set('use_smooth',np.ones(len(f),bool))
    q.normals_split_custom_set_from_vertices(normals.tolist())
 q.materials.append(mat)
 return q
def link(name,coll,mesh=None,parent=None):
 obj=bpy.data.objects.new(name,mesh);coll.objects.link(obj);obj.parent=parent
 if mesh is None:obj.empty_display_type='PLAIN_AXES';obj.empty_display_size=2.1
 return obj
def newcollection(scene,name):
 c=bpy.data.collections.new(name);scene.collection.children.link(c)
 return c
def mechanism(k,s):
 mat=materials();groups={}
 for n,t in [('socket','01 · 插座'),('plug','02 · 插头本体'),('ring','03 · 螺母与旋转尾环')]:
    c=newcollection(s,t);p=link(n,c);p['归属']=t;groups[n]=p
    if n=='plug':p.location.z=18
    if n=='ring':p.parent=groups['plug']
 marks=newcollection(s,'04 · 标号示意（无质量）')
 for n,meta,xyz,v,f,normal in read_glb(k):
    group=meta['group'];label=meta['label'];parent=groups[group];c=parent.users_collection[0]
    geo=addmesh(n,v,f,normal,mat[choose(n,meta['material'])])
    if len(xyz)>1:
        sub=bpy.data.collections.new(label+' · '+str(len(xyz)));c.children.link(sub);c=sub
    for j,where in enumerate(xyz):
        obj=link(label+(' · %03d'%(j+1)if len(xyz)>1 else ''),c,geo,parent);obj.location=where
        obj['cad_id']=n;obj['group_id']=group;obj['item_no']=j+1
        if n=='P26_rear_collar':obj['标注']='与金属螺母刚性同转同移。'
 for f in sorted((root/'构建/标识').glob('*.npz')):
    a=np.load(f,allow_pickle=False);n=f.stem
    g='socket'if n.startswith('S20')else'plug' if n.endswith('ink')else'ring'
    o=link(n,marks,addmesh(n,a['v'].astype('f4'),a['f'].astype('i4'),None,mat['paint'if n.endswith('ink')else'dark']),groups[g])
    o['display_only']=True
 return groups
def view(pos,target,up=(0,1,0)):
 z=(Vector(pos)-Vector(target)).normalized();x=Vector(up).cross(z).normalized();y=z.cross(x)
 a=Matrix((x,y,z)).transposed().to_4x4();a.translation=Vector(pos);return a
def studio(s):
 col=newcollection(s,'05 · 摄影棚与相机')
 w=bpy.data.worlds.new('柔和冷灰');s.world=w;w.use_nodes=True
 w.node_tree.nodes['Background'].inputs['Color'].default_value=(.34,.38,.48,1.)
 w.node_tree.nodes['Background'].inputs['Strength'].default_value=.55
 def panel(title,pos,width,height,watt,tint,target=(0,0,5)):
    l=bpy.data.lights.new(title,'AREA');l.shape='RECTANGLE';l.color=tint;l.size=width;l.size_y=height;l.energy=watt;l.use_shadow=True
    o=link(title,col,l);o.matrix_world=view(pos,target,up=(0,0,1)if abs(pos[2])<48 else(0,1,0))
 panel('主光',(38,88,-18),126,70,88000,(1,.967,.92))
 panel('长条侧光',(-78,35,33),124,24,125000,(.77,.89,1.))
 panel('低位反射',(45,-78,-22),132,46,39000,(.68,.8,1.))
 panel('近侧窄带',(91,9,0),123,8,14900,(.95,.98,1.))
 panel('接口补光',(35,18,-92),94,50,63500,(.89,.95,1.))
 panel('尾端描边',(14,28,110),100,62,68000,(1,.905,.76))
 panel('滚花侧条光',(57,57,51),114,17,36400,(.98,.985,1.))
 panel('冷色漫反射',(64,-19,54),112,46,31200,(.88,.95,1.))
 panel('窄边缘高光',(-49,-21,57),106,7,49000,(.81,.90,1.))
 panel('密封面补光',(90,0,-115),68,68,52200,(.88,.94,1.))
 cam=bpy.data.cameras.new('产品相机');cam.type='ORTHO';cam.ortho_scale=121;cam.clip_start=.5;cam.clip_end=1000.
 o=link('01 · 总装视角',col,cam);o.matrix_world=view((143,48,-73),(0,0,9.));s.camera=o
 col.hide_render=False
 # Directional cards remain hidden as viewport helpers, leaving the assembly easy to select.
 for obj in col.objects:obj.hide_set(True)
 return o
def record(s,groups,k):
 a=np.load(root/'验证/三维'/(k+'_7680.npz'),allow_pickle=False)['trace']
 fps=60;s.render.fps=fps;s.frame_start=1;s.frame_end=2+int(a[-1,0]*fps)
 g=groups['plug'];g.rotation_mode='QUATERNION';r=groups['ring'];r.rotation_mode='XYZ'
 s.timeline_markers.new('分开展示',frame=1)
 for i,t in enumerate([0,float(a[np.flatnonzero(a[:,7]>0)[0],0]),4.97,5.254,a[-1,0]]):
    s.timeline_markers.new(['已导向 · 开始','首次抵肩','卸力保持','反转','分离'][i],frame=min(s.frame_end,2+round(fps*t)))
 for frame in range(1,s.frame_end+1):
    if frame==1:
        g.location=(0.,0.,18.);g.rotation_quaternion=(1.,0.,0.,0.);r.location=(0.,0.,0.);r.rotation_euler=(0.,0.,0.)
    else:
        j=-1 if frame==s.frame_end else max(0,round(7680*(frame-2)/fps)-1)
        v=a[j];g.location=(v[77],v[78],-v[1]);g.rotation_quaternion=tuple(v[79:83])
        r.location=(0.,0.,v[2]);r.rotation_euler=(0.,0.,-v[20])
    for obj,path in [(g,'location'),(g,'rotation_quaternion'),(r,'location'),(r,'rotation_euler')]:
        obj.keyframe_insert(data_path=path,frame=frame)
 for obj in [g,r]:
    act=obj.animation_data.action
    for layer in act.layers:
        for strip in layer.strips:
            for b in strip.channelbags:
                for f in b.fcurves:
                    for p in f.keyframe_points:p.interpolation='CONSTANT'if p.co[0]==1 else'LINEAR'
 s.frame_set(1)
 s['记录']='第 1 帧是分开展示，从第 2 帧开始回放三维接触轨迹。弹性零件保持参考表面。'
def prefs(s):
 s.render.engine='CYCLES';s.cycles.samples=44;s.cycles.use_denoising=True
 s.cycles.max_bounces=6;s.cycles.glossy_bounces=4;s.cycles.diffuse_bounces=2
 s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGBA';s.render.film_transparent=True
 s.render.resolution_x=1840;s.render.resolution_y=1130;s.render.resolution_percentage=100
 s.view_settings.view_transform='AgX'
 s.view_settings.look='AgX - Medium High Contrast';s.view_settings.exposure=.0
 s.render.filepath='//J599.png';s.render.use_persistent_data=False
 s.unit_settings.system='METRIC';s.unit_settings.scale_length=.001;s.unit_settings.length_unit='MILLIMETERS'
def gpu(s):
 try:
    p=bpy.context.preferences.addons['cycles'].preferences;p.compute_device_type='OPTIX';p.refresh_devices()
    ok=False
    for d in p.devices:
        d.use=d.type=='OPTIX';ok|=d.use
    if ok:s.cycles.device='GPU'
 except Exception as error:print('using CPU',str(error))
def save_scene(k,out,animate=False):
 bpy.ops.wm.read_factory_settings(use_empty=True)
 s=bpy.context.scene;s.name='苏州闽航 J599 第5版 · '+tags[k].split(' ')[1];prefs(s)
 s['配置']=k;s['产品']='J599/26FJ35PN × J599/20FJ35SN'
 s['证据']='第 5 版工程假设，结构与接触状态见同包说明。'
 groups=mechanism(k,s);camera=studio(s)
 if animate:record(s,groups,k)
 for areas in bpy.context.screen.areas:
    if areas.type=='VIEW_3D':
        sp=areas.spaces.active;sp.overlay.show_overlays=False;sp.clip_start=.1;sp.clip_end=2000
        sp.region_3d.view_rotation=camera.matrix_world.to_quaternion();sp.region_3d.view_distance=83.;sp.region_3d.view_location=(0,0,9);sp.region_3d.view_perspective='ORTHO'
        sp.shading.light='STUDIO';sp.shading.color_type='MATERIAL';sp.shading.show_cavity=True;sp.shading.cavity_type='BOTH';sp.shading.show_specular_highlight=True
 bpy.context.view_layer.update()
 bpy.context.preferences.filepaths.save_version=0
 out.mkdir(exist_ok=True,parents=True)
 bpy.ops.wm.save_as_mainfile(filepath=str(out/(tags[k]+'.blend')),compress=True,check_existing=False)
 return s,groups,camera
def render_still(s,groups,cam,k,folder,style):
 gpu(s)
 s.cycles.samples=58 if style!='draft'else 9
 s.render.resolution_percentage=100 if style!='draft'else 68
 folder.mkdir(exist_ok=True,parents=True)
 if s.frame_end>250 or os.getenv('S5_STATIC_INSPECTION'):
    for o in (groups['plug'],groups['ring']):
        if o.animation_data:o.animation_data_clear()
 if style=='hero':
    # Both front faces can be inspected in this display pose only.
    g=groups['plug'];g.location=(-20.8,-4.,8.)
    g.rotation_mode='QUATERNION';g.rotation_quaternion=Quaternion((0,1,0),-math.radians(151))
    g.rotation_quaternion=Quaternion((1,0,0),math.radians(17))@g.rotation_quaternion
    a=groups['socket'];a.location=(24.0,1.,11.2)
    a.rotation_euler=(math.radians(-20),math.radians(-29),math.radians(-5))
    cam.matrix_world=view((0,0,174),(2,1,0));cam.data.ortho_scale=137.
 elif style=='faces':
    g=groups['plug'];g.location=(28,0,0);g.rotation_mode='QUATERNION';g.rotation_quaternion=Quaternion((0,1,0),math.pi)
    groups['socket'].location=(-28,0,0)
    cam.matrix_world=view((0,0,175),(0,0,0));cam.data.ortho_scale=121
 elif style=='exploded':
    keep={'P26_housing','P26_coupling_ring','P26_mark','P26_rear_collar','P26_rear_stop','P26_snap_ring','P26_shield','P26_shield_ring'}
    for o in s.objects:
        if o.type!='MESH':continue
        n=o.get('cad_id','');o.hide_render=n not in keep
        if n in keep:
            o.location.z+= {'P26_coupling_ring':44.,'P26_mark':44.,'P26_rear_stop':62.,'P26_snap_ring':82.,'P26_rear_collar':101.}.get(n,0.)
    # Spread along the axis, preserving the installation order from the cable end.
    groups['plug'].location=(0.,0.,0.)
    cam.matrix_world=view((182,40,15),(0,0,62));cam.data.ortho_scale=151;s.render.resolution_x=2210;s.render.resolution_y=1040
 elif style=='opposite':cam.matrix_world=view((150,50,82),(0,0,10.))
 s.render.filepath=str(folder/(k+'_'+style+'.png'));bpy.ops.render.render(write_still=True)
def volume(v,f):
 v=v.astype('f8');o=v.mean(0);v=v-o
 return float(np.einsum('ij,ij->',v[f[:,0]],np.cross(v[f[:,1]],v[f[:,2]]))/6)
def verify(k,out,dst,anim):
 path=out/(tags[k]+'.blend')
 bpy.ops.wm.open_mainfile(filepath=str(path));s=bpy.context.scene;s.frame_set(1);bpy.context.view_layer.update()
 objs=[o for o in s.objects if o.get('cad_id')]
 exp=0.;got=0.;errv=0.;errp=0.;report={}
 for name,met,xyz,v,f,n in read_glb(k):
    items=sorted([o for o in objs if o['cad_id']==name],key=lambda o:o['item_no'])
    assert len(items)==len(xyz)
    mesh=items[0].data
    vs=np.empty(len(mesh.vertices)*3,'f4');mesh.vertices.foreach_get('co',vs);vs=vs.reshape(-1,3)
    fs=np.empty(len(mesh.loops),'i4');mesh.loops.foreach_get('vertex_index',fs);fs=fs.reshape(-1,3)
    assert np.isfinite(vs).all()and np.array_equal(fs,f)
    assert all(o.parent.name==met['group']and o.data==mesh for o in items)
    for j,o in enumerate(items):
        e=np.max(abs(np.asarray(o.matrix_world.translation)-xyz[j]-np.array([0,0,0. if name.startswith('S20')else 18.])))
        errp=max(errp,float(e))
    errv=max(errv,float(np.max(abs(vs-v))))
    v1=volume(v,f)*len(items);v2=volume(vs,fs)*len(items)
    exp+=v1;got+=v2;report[name]=[len(items),len(f),v2]
 assert abs(got/exp-1.)<1.e-6 and errp<4.e-6 and errv<1.e-5
 assert s.objects['ring'].parent.name=='plug'
 result=dict(asset=path.name,source=sha(path),glb=sha(root/'总装'/(tags[k]+'.glb')),volume_mm3=got,glb_reference_mm3=exp,relative_difference=got/exp-1,
             instances=len(objs),groups=report,max_coordinate_difference_mm=errv,max_placement_difference_mm=errp,version=bpy.app.version_string,animated=anim)
 if anim:
    db=np.load(root/'验证/三维'/(k+'_7680.npz'),allow_pickle=False)['trace']
    rear=next(o for o in objs if o.get('cad_id')=='P26_rear_collar');sleeve=next(o for o in objs if o.get('cad_id')=='P26_coupling_ring')
    checks=[]
    for frame in [2,174,275,303,377,s.frame_end]:
        s.frame_set(frame)
        x=db[-1 if frame==s.frame_end else max(0,round(7680*(frame-2)/s.render.fps)-1)]
        e1=max(abs(np.asarray(rear.matrix_world)-np.asarray(sleeve.matrix_world)).ravel());e2=abs(s.objects['ring'].location.z-x[2]);e3=abs(s.objects['ring'].rotation_euler.z+x[20])
        assert max(e1,e2,e3)<2.e-5
        checks.append([frame,float(e1),float(e2),float(e3)])
    result['frames']=checks
 dst.mkdir(exist_ok=True,parents=True)
 (dst/(k+'_Blender.json')).write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
 print('Blender readback',k,len(objs),got,errv,errp,flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--evidence',type=Path,required=True)
 ap.add_argument('--sets',default='ABC');ap.add_argument('--static',action='store_true');ap.add_argument('--render',nargs='*',default=[])
 opts=ap.parse_args(sys.argv[sys.argv.index('--')+1:]);opts.output=opts.output.resolve();opts.evidence=opts.evidence.resolve()
 for key in opts.sets:
    s,groups,cam=save_scene(key,opts.output,not opts.static)
    verify(key,opts.output,opts.evidence,not opts.static)
    for style in opts.render:
        bpy.ops.wm.open_mainfile(filepath=str(opts.output/(tags[key]+'.blend')));s=bpy.context.scene
        groups={n:s.objects[n]for n in ['socket','ring','plug']}
        render_still(s,groups,s.camera,key,opts.evidence,style)
