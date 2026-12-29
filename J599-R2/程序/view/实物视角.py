"""Render the R2 assembly directly from the tessellated CAD. No photographic textures."""
import bpy,math,sys,os,json,numpy as np,time
from pathlib import Path
from mathutils import Vector,Matrix
H=Path(__file__).resolve().parents[2];source=H/'构建/mesh'
algo=json.loads((source/'design.json').read_text());spec=algo['config']
src=algo['parts'];C=spec['contact'];L=spec['ratchet'];S=spec['shell']
cameraPoints=json.loads((H/'验证/图像/侧照拟合.json').read_text())
pi=math.pi;deg=pi/180.
directory=H/'视图/渲染';directory.mkdir(exist_ok=True)
opts=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else ['pair']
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
    sc.render.engine='CYCLES';sc.cycles.samples=int(os.getenv('J599_SAMPLES','24'))
    sc.render.use_stamp_filename=False
    sc.cycles.use_adaptive_sampling=True;sc.cycles.adaptive_threshold=.035
    sc.cycles.use_denoising=True;sc.cycles.max_bounces=6;sc.cycles.diffuse_bounces=3;sc.cycles.glossy_bounces=4
    sc.cycles.sample_clamp_indirect=4.;sc.cycles.seed=259935
    try:
        pref=bpy.context.preferences.addons['cycles'].preferences;backend=os.environ.get('J599_RENDER','OPTIX')
        pref.compute_device_type=backend;pref.refresh_devices();ok=False
        for d in pref.devices:d.use=d.type==backend;ok=ok or d.use
        if ok:sc.cycles.device='GPU'
    except Exception:pass
    sc.view_settings.view_transform='AgX'
    try:sc.view_settings.look='AgX - Medium High Contrast'
    except Exception:pass
    sc.view_settings.exposure=-.52;sc.render.image_settings.file_format='PNG'
    sc.render.image_settings.color_mode='RGB';sc.render.resolution_percentage=int(os.getenv('J599_RES','100'))
    world=bpy.data.worlds.new('柔光环境');sc.world=world;world.use_nodes=True
    bg=world.node_tree.nodes.get('Background')
    bg.inputs[0].default_value=(.44,.47,.49,1);bg.inputs[1].default_value=.31
    return sc
def materials():
    return {
      'aluminum':new('化学镀镍铝合金','#d3cdbc',.97,.247,True),
      'S20_face':new('插座深灰导入面','#383c3d',.06,.52,True),
      'P26_fixed':new('深色尾卡环','#273131',.12,.43,True),'P26_moving':new('浅色动棘轮','#bcb29a',.05,.47,True),
      'steel':new('弹簧钢','#dee1e4',.92,.29,True),'copper':new('铜合金','#d1af6b',.79,.29),
      'seal':new('界面密封硅胶','#439876',.025,.54,True),'grommet':new('绿色封线体','#009c4f',.015,.49,True),
      'S20_gasket':new('周边密封','#213832',0,.58,True),
      'edge':new('浅色绝缘环','#dae2cb',0,.37),
      'insulator':new('绝缘基座','#535d59',.03,.50),
      'type':new('深蓝标识','#062c45',.03,.40),
      'ink':new('白色标号','#fdf9e4',.01,.44),
      'blue':new('后释放蓝带','#0083d9',.15,.26),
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
    for n,name in [('housing','01 · 插头本体'),('nut','02 · 螺套'),('washer','03 · 波形垫圈'),('move','04 · 动棘轮'),('fixed','05 · 静棘轮'),('socket','06 · 插座'),('optional','07 · B C  金属插孔'),('free','08 · A B  空孔密封'),('pins','09 · C  装针密封与插针')]:
        c=bpy.data.collections.new(name);sc.collection.children.link(c)
        m=bpy.data.objects.new(name,None);m.empty_display_type='PLAIN_AXES';m.empty_display_size=2;c.objects.link(m)
        groups[n]=m
    contents={}
    for p in src:
        if p.get("localCell"):continue
        n=p['name']
        k={'C':'pins','AB':'free','BC':'optional'}.get(p['mask']) or ( 'fixed' if n=='P26_fixed' else {'socket':'socket','plug':'housing','ring':'nut','wave':'washer','drive':'move'}[p['group']])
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
    opts={k:Matrix.Identity(4)for k in groups}
    n=0.
    if name in ('pair','profile'):
        D=13.62;psi=96.07226208372052;turn=R(-psi)
        n=L['height']*min((psi*L['count']/360%1)/L['broad_fraction'],(1-psi*L['count']/360%1)/(1-L['broad_fraction']))
        # Orient the shared axis along -Y and the master key vertically.
        clock=S['grip']['registered_roll_deg']
        A=R(90,'X')@R(clock)
        for k in ('housing','fixed','nut','washer','move'):
            opts[k]=A@T(0,0,-D)@(turn if k in ('nut','washer','move') else R(0))@T(0,0,-n if k=='move' else 0)
        for k in ('socket','optional'):opts[k]=A
        if name=='pair':lens((135.,-37.,35.),(0,6,0),camera_lens=48.)
        else:lens((111.,-.5,2.1),(0,6,0),camera_lens=38.)
        sc.render.resolution_x=1760;sc.render.resolution_y=1160
        # Tilt the table normal to support the flat and the rear metal skirt.
        # Physical support is in the world frame; optical roll is independent.
        rf=23*math.cos(clock*deg)+(23-S['flange_chamfer'])*math.sin(clock*deg)
        rb=S['grip']['back_radius']
        b=S['ring_end']-.18-D;d=S['flange_end']-S['flange_thickness']
        tilt=math.atan((rf-rb)/(d+b))
        pad=background(-rb*math.cos(tilt)-b*math.sin(tilt)-.015,'#30383d')
        pad.rotation_euler.x=-tilt
    elif name=='separate':
        for k in ('housing','fixed','nut','washer','move'):opts[k]=T(0,-33,0)@R(66.)
        for k in ('socket','optional'):opts[k]=T(0,33,S['socket_length'])@R(20.6)
        lens((170.,-8.,53.),(0,0,15),camera_lens=44.)
        sc.render.resolution_x=1960;sc.render.resolution_y=1140
        background(-.06,'#323a40')
    elif name=='face':
        for k in ('housing','fixed','nut','washer','move'):opts[k]=T(0,-28,0)@R(164.)
        for k in ('socket','optional'):opts[k]=T(0,28,S['socket_length'])@R(83.)
        lens((23.,-3.,177.),(0,0,20.),camera_lens=45.)
        sc.render.resolution_x=1960;sc.render.resolution_y=1190
        background(-.075,'#343c41')
    elif name in ('full','pins','unloaded'):
        for k in ('housing','fixed','nut','washer','move'):
            opts[k]=T(0,-28.7,S['plug_length'])@R(6.)@R(180.,'Y')
        for k in ('socket','optional'):opts[k]=T(0,28.7,S['socket_length'])@R(-4.)
        if name=='pins':
            lens((19.,-26.,102.),(0,-28.7,25.),camera_lens=46.5)
            sc.render.resolution_x=1470;sc.render.resolution_y=1330
        else:
            lens((32.,-6.,182.),(0,0,21.),camera_lens=44.5)
            sc.render.resolution_x=2000;sc.render.resolution_y=1160
        background(-.045,'#303a41')
    elif name=='lock':
        clock=S['grip']['registered_roll_deg']
        A=R(90,'X')@R(clock)
        opts['fixed']=T(0,-32.,0)@R(-24.)@A@T(0,0,-22.)
        opts['washer']=T(0,32.,-.7)@R(15.)@A@T(0,0,-19.35)
        opts['move']=R(29.)@A@T(0,0,-20.5)
        lens((133.,0.,36.),(0,0,.4),camera_lens=43.)
        background(-22.2,'#45525b')
        sc.render.resolution_x=1800;sc.render.resolution_y=1050
    else:raise ValueError(name)
    opts['free']=opts['pins']=opts['housing']
    full=name in ('full','pins')
    for k,g in groups.items():
        g.matrix_world=opts[k]
        c=g.users_collection[0]
        c.hide_render=c.hide_viewport=((name=='pins'and k in ('socket','optional')) or (k=='free'if full else k in ('optional','pins')) or (name=='lock' and k not in ('fixed','washer','move')))
    mesh,v=contents['wave']
    b=v.copy();b[:,2]-=n*.5*(1.+np.cos(L['wave_count']*np.arctan2(v[:,1],v[:,0])))
    mesh.vertices.foreach_set('co',b.reshape(-1));mesh.update()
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
    if os.getenv('J599_SAVE')==name:
        for a in bpy.context.screen.areas:
            if a.type=='VIEW_3D':
                sp=a.spaces.active
                sp.region_3d.view_perspective='CAMERA'
                sp.overlay.show_overlays=False
                sp.shading.color_type='MATERIAL'
        sc['Condition']='A 只开 08。B 开 07、08。C 开 07、09，关闭 08。前三种配置都保留 01–06。'
        sc['Evidence']='J599 III assembly reference. Internal dimensions and force are engineering estimates.'
        bpy.context.preferences.filepaths.save_version=0
        bpy.ops.wm.save_as_mainfile(filepath=str(H/'模型/CAD/J599_R2.blend'),compress=True)
    sc.render.filepath=str(Path(os.environ.get('J599_IMG',directory))/('R2_'+name+'.png'))
    bpy.ops.render.render(write_still=True)
