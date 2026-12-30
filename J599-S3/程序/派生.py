"""Generate a clean S3 construction tree from the common J599/25-35 components.
No changes to the original R2 build, control files or observations are made.
"""
import argparse,sys,shutil,json,hashlib,math
from pathlib import Path
base=Path(__file__).resolve().parents[1]
old=base.parent/'J599-R2'
new=base/'构建/套件'
def read(p):return json.loads(p.read_text())
def put(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def cp(src,dst):
    if not src.is_file():raise FileNotFoundError(src)
    dst.parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(src,dst)
def copy_files(source,destination,patterns,skip=()):
    for pattern in patterns:
        for p in sorted(source.glob(pattern)):
            if p.is_file() and p.name not in skip and '__pycache__'not in p.parts:
                cp(p,destination/p.relative_to(source))
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def setup():
    raw=read(base/'样件记录.json');obs=raw['observation']
    cfg=read(old/'模型/spec.json')
    L=cfg['ratchet']
    period_before=360/L['count']
    width=period_before*(1.-L['broad_fraction'])
    order=obs['reverse_catches']/obs['turns_approx']
    assert order==3. and obs['first_angle_deg'] is None
    period=360/order
    L.update(count=int(order),broad_fraction=1-width/period,basis=raw['effective']['interpretation'])
    cfg.update(version=raw['effective']['build'],observation=obs)
    record=dict(input_sha256=sha(base/'样件记录.json'),parent_spec_sha256=sha(old/'模型/spec.json'),
                equivalent_order=order,period_deg=period,reverse_rise_deg=width,tighten_rise_deg=period-width,
                lift_mm=L['height'],start_phase_deg=L['phase_deg'],first_observed_deg=None,
                independent_measurement=False)
    if new.exists():raise FileExistsError('Use a fresh construction directory')
    if shutil.disk_usage(base).free<305*2**30:raise RuntimeError('disk reserve')
    for d in ['程序/view','验证/力学/整圈','验证/机构','验证/图像','验证/几何','视图','构建/mesh','模型/CAD']:
        (new/d).mkdir(parents=True,exist_ok=True)
    put(new/'模型/spec.json',cfg)
    put(base/'验证/参数来源.json',record)
    copy_files(old,new,['模型/CAD/*_one_piece.step','模型/CAD/components/*.step','模型/备选/**/*','模型/j599/*.py','模型/contacts.csv',
      '模型/力学/**/*.csv','模型/力学/**/*.json','模型/力学/**/*.cpp','模型/力学/**/*.hpp','模型/表面/*',
      '验证/几何/零件/*.json','验证/几何/装针静态复核.json','验证/备选/*.json','验证/备选针/*.json',
      '程序/*.py','程序/装配文档.FC.py','程序/view/*.js','程序/view/*.html','程序/view/*.py','程序/view/*.cjs'],
      ('P26_moving.step','P26_fixed.step','P26_moving.json','P26_fixed.json','J599_contact.npz'))
    def edit(name,*patches):
        p=new/'程序'/name
        s=p.read_text()
        for a,b in patches:
            if a not in s:raise ValueError((name,a))
            s=s.replace(a,b)
        p.write_text(s)
    # Split long ramps into short spline spans, always keeping exact crests and valleys.
    edit('棘轮.py',('    def face(t):return z+depth(t)','''    limits=np.r_[np.concatenate([np.linspace(a,b,1+max(1,math.ceil((b-a)/(pi/18))))[:-1] for a,b in zip(limits,limits[1:])]),limits[-1]]
    def face(t):return z+depth(t)'''))
    edit('棘轮检具.py',('[(0,0),(.395,.52),(.79,1.),(.925,.2)]',"""[(0,0),(.5*L['broad_fraction'],.52),(L['broad_fraction'],1.),(.5*(1+L['broad_fraction']),.2)]"""))
    edit('总图.py',("'moving':'动棘轮'","'moving':'等效动轮'"),("'fixed':'静棘轮与尾部卡环'","'fixed':'等效静轮与尾部卡环'"))
    edit('装配文档.FC.py',('J599_R2','J599_S3'),('防松件的尺寸、材料及齿数为参考配置。','按一圈三次建立等效防松面。内部实体没有经过拆检。'))
    print(new,record)
def collect():
    pats=['模型/CAD/J599_*.step','模型/CAD/*.FCStd','模型/CAD/J599_S3.blend','视图/渲染/S3_*.png','验证/几何/Blender回读.json','模型/CAD/*_one_piece.step','模型/CAD/components/*.step','模型/spec.json','模型/parts.json','模型/mass.json','模型/contacts.csv',
          '模型/交换/*.glb','模型/备选/**/*','模型/j599/*.py','模型/力学/**/*.csv','模型/力学/**/*.json',
          '模型/力学/**/*.cpp','模型/力学/**/*.hpp','模型/表面/*','验证/几何/零件/P26_moving.json',
          '验证/几何/零件/P26_fixed.json','验证/几何/*回读*.json','验证/几何/闭合表面.json','验证/几何/抓握截面.json',
          '验证/几何/glTF.json','验证/几何/浏览器检视.json','验证/几何/预览牙面.json','验证/机构/*.json','视图/*.html','视图/*license.txt']
    copy_files(new,base,pats)
    for p in (base/'模型/j599').glob('*.py'):
        p.write_text(p.read_text().rstrip()+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['setup','collect'])
    a=p.parse_args()
    globals()[a.action]()
