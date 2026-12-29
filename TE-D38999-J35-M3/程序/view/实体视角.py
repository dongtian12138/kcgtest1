"""Render the M3 assembly directly from the tessellated CAD. No photographic textures."""
import bpy,math,sys,os,json,numpy as np,time
from pathlib import Path
from mathutils import Vector,Matrix
H=Path(__file__).resolve().parents[2];source=H/'构建/mesh'
algo=json.loads((source/'design.json').read_text());spec=algo['config']
src=algo['parts'];C=spec['contact'];L=spec['ratchet'];S=spec['shell']

pi=math.pi;deg=pi/180.
directory=H/'视图/渲染';directory.mkdir(exist_ok=True)
opts=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else ['separated']
def linear(code):
    h=code.lstrip('#');return tuple(float(int(h[i:i+2],16)/255.)**2.2 for i in (0,2,4))+(1.,)
def new(name,colour,metal=0.,rough=.4,bump=False):
    mat=bpy.data.materials.new(name);mat.use_nodes=True;mat.diffuse_color=linear(colour)
    t=mat.node_tree;nodes=t.nodes;links=t.links
    bs=nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=linear(colour)
    bs.inputs['Metallic'].default_value=metal;bs.inputs['Roughness'].default_value=rough
    if bump:
        use_metal=metal>.70
        co=nodes.new('ShaderNodeTexCoord');co.location=(-1090,-200)
        m=nodes.new('ShaderNodeVectorMath');m.operation='MULTIPLY';m.location=(-890,-200)
        m.inputs[1].default_value=(1.06,1.06,42.) if use_metal else (6.,6.,6.)
        links.new(co.outputs['Object'],m.inputs[0])
        n=nodes.new('ShaderNodeTexNoise');n.location=(-690,-180)
        n.inputs['Scale'].default_value=1.5
        n.inputs['Detail'].default_value=2.4
        links.new(m.outputs[0],n.inputs['Vector'])
        ramp=nodes.new('ShaderNodeMapRange');ramp.location=(-405,-110)
        ramp.inputs['To Min'].default_value=rough*.58;ramp.inputs['To Max'].default_value=rough*1.42
        links.new(n.outputs['Fac'],ramp.inputs['Value']);links.new(ramp.outputs['Result'],bs.inputs['Roughness'])
        shade=nodes.new('ShaderNodeBump');shade.location=(-380,-350)
        shade.inputs['Strength'].default_value=.28 if use_metal else .34;shade.inputs['Distance'].default_value=.00175 if use_metal else .013
        links.new(n.outputs['Fac'],shade.inputs['Height']);links.new(shade.outputs[0],bs.inputs['Normal'])
        if use_metal:
            b=nodes.new('ShaderNodeBevel');b.location=(-625,-490);b.samples=4;b.inputs['Radius'].default_value=.043
            links.new(b.outputs['Normal'],shade.inputs['Normal'])
    return mat
def prepare():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc=bpy.context.scene
    sc.unit_settings.system='METRIC';sc.unit_settings.scale_length=.001;sc.unit_settings.length_unit='MILLIMETERS'
    sc.render.engine='CYCLES';sc.cycles.samples=int(os.getenv('M3_SAMPLES','24'))
    sc.render.use_stamp_filename=False
    sc.cycles.use_adaptive_sampling=True;sc.cycles.adaptive_threshold=.035
    sc.cycles.use_denoising=True;sc.cycles.max_bounces=6;sc.cycles.diffuse_bounces=3;sc.cycles.glossy_bounces=4
    sc.cycles.sample_clamp_indirect=4.;sc.cycles.seed=259935
    try:
        pref=bpy.context.preferences.addons['cycles'].preferences;backend=os.environ.get('M3_RENDER','OPTIX')
        pref.compute_device_type=backend;pref.refresh_devices();ok=False
        for d in pref.devices:d.use=d.type==backend;ok=ok or d.use
        if ok:sc.cycles.device='GPU'
    except Exception:pass
    sc.view_settings.view_transform='AgX'
    try:sc.view_settings.look='AgX - Medium High Contrast'
    except Exception:pass
    sc.view_settings.exposure=-.52;sc.render.image_settings.file_format='PNG'
    sc.render.image_settings.color_mode='RGB';sc.render.resolution_percentage=int(os.getenv('M3_RES','100'))
    world=bpy.data.worlds.new('柔光环境');sc.world=world;world.use_nodes=True
    bg=world.node_tree.nodes.get('Background')
    bg.inputs[0].default_value=(.44,.47,.49,1);bg.inputs[1].default_value=.31
    return sc
def materials():
    return {
      'aluminum':new('化学镀镍铝合金','#cfcec8',.97,.247,True),
      'S20_face':new('插座深灰导入面','#383c3d',.06,.52,True),
      'P26_fixed':new('深色尾卡环','#273131',.12,.43,True),'P26_moving':new('浅色动棘轮','#bcb29a',.05,.47,True),
      'steel':new('弹簧钢','#dee1e4',.92,.29,True),'copper':new('铜合金','#e5bb62',.8,.26),'spring':new('冲压双片簧','#cf9b4a',.88,.30),'P26_keeper':new('止退保持环','#92877a',.86,.28),
      'seal':new('界面密封硅胶','#387c6b',.025,.54,True),'grommet':new('绿色封线体','#2b6958',.015,.49,True),
      'S20_gasket':new('周边密封','#213832',0,.58,True),
      'edge':new('浅色绝缘环','#dae2cb',0,.37),
      'insulator':new('绝缘基座','#535d59',.03,.50),
      'type':new('深蓝标识','#062c45',.03,.40),
      'ink':new('白色标号','#fdf9e4',.01,.44),
      'blue':new('后释放蓝带','#216c92',.15,.26),
      'red':new('到位红带','#c21131',.18,.24)}
def choose(p):
    n=p['name'];key=p['kind']
    if n.endswith('grommet'):return 'grommet'
    if n.endswith('insulator_rim'):return 'edge'
    if n.endswith('_type'):return 'type'
    if n.endswith(('_mark','_blue')):return 'blue'
    if n=='S20_red':return 'red'
    if n in mats:return n
    return key
def assembly():
    groups={}
    for n,name in [('housing','01 · 插头本体'),('nut','02 · 连接螺套'),('keeper','03 · 止退保持环'),('leaves','04 · 三组双片簧'),('socket','05 · 插座'),('pins','06 · 128 根插针'),('tube','07 · 128 组插孔')]:
        c=bpy.data.collections.new(name);sc.collection.children.link(c)
        m=bpy.data.objects.new(name,None);m.empty_display_type='PLAIN_AXES';m.empty_display_size=2;c.objects.link(m)
        groups[n]=m
    contents={}
    for p in src:
        if p.get("localCell"):continue
        n=p['name']
        k={'P26_pin':'pins','P26_keeper':'keeper','P26_blades':'leaves','S20_hood':'tube','S20_leaf':'tube','S20_sleeve':'tube'}.get(n) or {'socket':'socket','plug':'housing','ring':'nut'}[p['group']]
        parent=groups[k]
        a=np.load(source/(n+'.npz'));v=np.ascontiguousarray(a['v'],dtype='f');f=np.ascontiguousarray(a['f'],dtype='i')
        mesh=bpy.data.meshes.new(n);mesh.vertices.add(len(v));mesh.vertices.foreach_set('co',v.reshape(-1))
        mesh.loops.add(f.size);mesh.loops.foreach_set('vertex_index',f.reshape(-1));mesh.polygons.add(len(f))
        mesh.polygons.foreach_set('loop_start',np.arange(0,f.size,3,dtype=np.int32));mesh.update()
        if not p['art']:
            mesh.polygons.foreach_set('use_smooth',np.ones(len(f),bool))
        mesh.materials.append(mats[choose(p)])
        if n=='P26_wave':contents['wave']=(mesh,v.copy())
        for i,xyz in enumerate(p['xyz']):
            suffix=' · %03d'%(i+1) if len(p['xyz'])>1 else ''
            obj=bpy.data.objects.new(n+'  '+p['label']+suffix,mesh)
            parent.users_collection[0].objects.link(obj);obj.parent=parent
            obj.location=xyz;obj['CAD ID']=n
        print('part',n,len(f),flush=True)
    return groups,contents
def T(x=0,y=0,z=0):return Matrix.Translation((x,y,z))
def R(angle,axis='Z'):return Matrix.Rotation(angle*deg,4,axis)
def lens(pos,target,up=(0,0,1),camera_lens=50.,ortho=None):
    z=(Vector(pos)-Vector(target)).normalized();x=Vector(up).cross(z).normalized();y=z.cross(x)
    A=Matrix((x,y,z)).transposed().to_4x4();A.translation=Vector(pos)
    cam.matrix_world=A
    cam.data.type='ORTHO'if ortho else 'PERSP'
    if ortho:cam.data.ortho_scale=ortho
    cam.data.lens=camera_lens
    cam.data.clip_start=.2;cam.data.clip_end=2200
def lamp(name,pos,target,size,other,watts,color):
    d=bpy.data.lights.new(name,'AREA');d.shape='RECTANGLE';d.energy=watts;d.size=size;d.size_y=other;d.color=color
    o=bpy.data.objects.new(name,d);rig.objects.link(o);o.location=pos
    o.rotation_euler=(Vector(target)-o.location).to_track_quat('-Z','Y').to_euler()
def background(z,shade):
    m=bpy.data.meshes.new('拍摄台')
    arc=[(420,z),(-110,z)]+[(-110.-95.*math.sin(t),z+95.*(1.-math.cos(t))) for t in np.linspace(.0,pi*.5,66)[1:]]+[(-205,550)]
    m.from_pydata([(x,y,b) for x,b in arc for y in (-800.,800.)],[],[(k,k+1,k+3,k+2)for k in range(0,2*len(arc)-2,2)])
    m.update();m.materials.append(new('底面',shade,.02,.62,True))
    o=bpy.data.objects.new('拍摄台',m);rig.objects.link(o)
    return o
def assembly_pose(name):
    groups_used=set(groups)
    opts={k:Matrix.Identity(4)for k in groups}
    sc.render.resolution_x=2000;sc.render.resolution_y=1160
    if name=='face':
        for k in ('housing','pins','nut','leaves','keeper'):opts[k]=T(0,-28.7,S['plug_length'])@R(10.)@R(180.,'Y')
        for k in ('socket','tube'):opts[k]=T(0,28.7,S['socket_length'])@R(-4.)
        lens((32.,-6.,182.),(0,0,21.),camera_lens=44.5)
        background(-.045,'#303a41')
    elif name in ('assembly','separated'):
        angle=161.8076951545867 if name=='assembly'else 8.0
        D=15.0114 if name=='assembly'else -12.
        base=R(90.,'X')@R(3.,'Z')
        for k in ('housing','pins','nut','leaves','keeper'):
            opts[k]=base@T(0,0,-D)@(R(-angle)if k in ('nut','leaves','keeper')else R(0))
        for k in ('socket','tube'):opts[k]=base
        if name=='assembly':
            lens((129.,-48.,44.),(0.,7.,0.),camera_lens=48.)
            sc.render.resolution_x=1700;sc.render.resolution_y=1280
        else:
            lens((130.,-45.,59.),(0.,-4.,0.),camera_lens=46.)
            sc.render.resolution_x=1900;sc.render.resolution_y=1200
        # Small presentation clearance. Keep the CAD rounded corners visible.
        background(-24.12,'#343e46')
    elif name=='lock':
        groups_used={'housing','keeper','leaves','nut'}
        B=R(90,'X')@R(22.)
        opts['housing']=T(0,-29.,0.)@B@T(0,0,-17.6)
        opts['nut']=T(0,28.,0)@R(-4.)@R(90,'X')@T(0,0,-12.)
        opts['keeper']=T(0,0,0)@R(-5.)@R(90,'X')@T(0,0,-18.)
        opts['leaves']=opts['keeper']
        lens((130.,-52.,50.),(0.,-1.,0.),camera_lens=42.)
        sc.render.resolution_x=2100;sc.render.resolution_y=1160
        background(-24.2,'#3c4c57')
    else:raise ValueError(name)
    for k,g in groups.items():
        g.matrix_world=opts[k]
        c=g.users_collection[0];c.hide_render=c.hide_viewport=k not in groups_used
def studio():
    lamp('顶柔光',(-26,-35,113),(0,0,0),175,85,195000,(1,.965,.92))
    lamp('窄主光',(64.,-34.,47.),(0,0,4),14,148,106000,(1,.975,.94))
    lamp('右侧反射板',(58.,96.,38.),(0,0,12.),155,25,156000,(.82,.91,1.))
    lamp('左侧补光',(5.,-104.,13.),(0,0,8.),39,152,118000,(1.,.94,.845))
    lamp('下边缘',(48,10,-20),(0,0,1),120,5,19500,(.96,.96,1.))
    lamp('后轮廓',(-63,9,87),(0,0,18.),33,172,129000,(.94,.96,1.))
sc=prepare();mats=materials();groups,contents=assembly()
cam=bpy.data.objects.new('工程相机',bpy.data.cameras.new('相机'));sc.collection.objects.link(cam);sc.camera=cam
for k,name in enumerate(opts):
    if k:
        for x in list(rig.objects):bpy.data.objects.remove(x,do_unlink=True)
        bpy.data.collections.remove(rig)
    rig=bpy.data.collections.new('布光与承台');sc.collection.children.link(rig)
    studio();assembly_pose(name);bpy.context.view_layer.update()
    if os.getenv('M3_SAVE')==name:
        for a in bpy.context.screen.areas:
            if a.type=='VIEW_3D':
                sp=a.spaces.active
                sp.region_3d.view_perspective='CAMERA'
                sp.overlay.show_overlays=False
                sp.shading.color_type='MATERIAL'
        sc['Condition']='Fully populated. Two staggered tracks, three pairs of blades per the DEUTSCH patent as a reference.'
        sc['Evidence']='D38999 M3 simulation model. Internal dimensions and force are engineering estimates.'
        bpy.context.preferences.filepaths.save_version=0
        bpy.ops.wm.save_as_mainfile(filepath=str(H/'模型/CAD/M3_pair.blend'),compress=True)
    sc.render.filepath=str(Path(os.environ.get('M3_IMG',directory))/('M3_'+name+'.png'))
    bpy.ops.render.render(write_still=True)
