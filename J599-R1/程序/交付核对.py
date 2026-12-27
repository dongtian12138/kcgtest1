"""Validate release artifacts without starting any simulation or changing registrations."""
from pathlib import Path
import hashlib,json,re,ast,csv,sys,zipfile,os
from urllib.parse import unquote
root=Path(__file__).resolve().parents[1];val=root/'验证'
def j(path):return json.loads((root/path).read_text())
def table(p):
    with (root/p).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def verify():
    for p in ('README.md','依据.md','验证报告.md','模型/接口说明.md','程序/复建说明.md'):
        n=root/p;bad=[]
        for href in re.findall(r'\]\(([^)]+)\)',n.read_text()):
            if not href.startswith(('http:','https:','#')) and not (n.parent/unquote(href)).exists():bad.append(href)
        assert not bad,(p,bad)
    for src in [*root.glob('程序/**/*.py'),*root.glob('模型/**/*.py')]:ast.parse(src.read_text())
    for s in ['冻版冲击检具设计','转环验证设计']:
        item=j('验证/力学/'+s+'.json');entries=item.get('files',item.get('source'))
        for path,h in entries.items():assert digest(root/path)==h,path
    for name,z in j('验证/几何/总图回读.json').items():
        assert z['valid'] and z['solids']==z['expected'] and abs(z['rel_error'])<1.e-6
        p=root/('模型/CAD/'+name+'.step')
        assert p.is_file() and p.read_bytes()[-120:].find(b'END-ISO-10303-21;')>=0
    a=j('验证/几何/FreeCAD回读.json');assert a['solids']==1346 and a['valid']
    with zipfile.ZipFile(root/'模型/CAD/J599_pair.FCStd')as z:
        assert 'Document.xml' in z.namelist() and z.testzip() is None
    assert j('验证/几何/导出位置.json')['number']==1346
    params=table('验证/几何/参数对照.csv');assert len(params)==62 and all(x['参数比对']=='范围内' for x in params)
    k=j('验证/几何/实体检具.json');assert len(k)==26 and all(x['matches'] for x in k)
    pins=table('模型/contacts.csv');assert len(pins)==128 and len(set(int(v['original_index_0']) for v in pins))==128
    for item in j('模型/parts.json'):
        assert (root/'模型'/item['file']).exists()
    s=j('模型/mass.json');d=s['catalog']['distributed']
    assert abs(d['core']['mass_g']+d['ring']['mass_g']-75.4)<1e-8
    assert abs(d['socket']['mass_g']-96.5)<1e-10
    allp=table('验证/力学/冻版检具.csv')
    assert len(allp)==51*8 and all(float(p['invalid'])==float(p['no_contact'])==0 for p in allp)
    assert len(set((r['pose'],r['speed_mm_s'])for r in allp))==51
    motion=table('验证/力学/转环留出复核.csv')
    assert len(motion)==8 and all(float(p['missing'])==0 and float(p['ideal_min_rad_s2'])<float(p['alpha'])<float(p['ideal_max_rad_s2']) for p in motion)
    assert all(float(p['signed'])*float(p['turn_deg'])>0 and abs(float(p['lead_diff_um']))<10 for p in motion)
    checks=j('验证/力学/密封检查.json')
    assert all(len(z['polygon_failures'])==0 and z['work_relative_error']<.01 and z['min_Jacobian']>0. for z in checks)
    for part in ('ring','lip'):
        record=max((z for z in checks if z['model']==part and z.get('law')=='log'),key=lambda v:v['mesh'])
        force=table('模型/力学/seal_'+part+'.csv')
        assert abs(float(force[-1]['normal_N_per_MPa'])-record['final_N_at_1MPa'])<1.e-8
        assert float(force[-1]['gauge_D_mm'])==15.0114
    assert j('验证/力学/阵列报告.json')['aligned']['engaged_leaves_cells']==128
    for name in ['网页检查','网页备用视图']:
        assert len(j('验证/'+name+'.json'))==11
    html=(root/'视图/J599.html').read_text()
    assert 'J599' in html and not any(k in html for k in ('__METADATA__','__BYTES__','__CODE__'))
    assert html.count('data:image/webp;base64,')>=14 and 'Copyright' in html
    print('PASS: release paths, STEP/FreeCAD, registration, 26 geometric gauges, 51 impact conditions, 8 load cases, FE curves and viewer.')
if __name__=='__main__':verify()

