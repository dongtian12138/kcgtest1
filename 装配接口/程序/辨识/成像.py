"""Connector-only optical registration. Apply the visible stationary shell
interval used by the new CAD to the existing axis reader. Retain every
algorithm, force/vision threshold, noise level and sensing frequency."""
from pathlib import Path
import os,re,sys,shutil,json,argparse,tempfile,hashlib,difflib
from 整程 import read,sha,base
sys.path.insert(0,str(base))
from 接口几何 import Model

def apply(src,dest):
    src=src.resolve(strict=True);dest=dest.resolve()
    if dest.exists()or dest.is_relative_to(src)or dest.is_relative_to(base):raise FileExistsError(dest)
    meta=read(src/'model_provenance.json');z=Model.from_build(meta)
    assert 'registered_L'in meta and 'optical_shell'not in meta
    dest.parent.mkdir(exist_ok=True,parents=True)
    if shutil.disk_usage(dest.parent).free<307*2**30:raise RuntimeError('reserve')
    if z.te:
        # The existing interval is fully exposed and its two rear levels coincide.
        assert z.S['plug_length']==meta['mount_geometry']['visual_dielectric_mm']
        assert z.S['ring_end']+z.S['ring_free_travel']<22.7 and z.S['plug_length']-z.S['rear_land']>26.3
        shutil.copytree(src,dest,ignore=shutil.ignore_patterns('bin','*.so','__pycache__','*.log'))
        (dest/'bin').mkdir(exist_ok=True)
        assert sha(src/'model_provenance.json')==sha(dest/'model_provenance.json')
        return
    # Interior support locations in connector coordinates; these are not
    # corrections learned from trial grades or absolute scene coordinates.
    lo,hi=meta['tray_profile_interval_mm'];assert lo==round(z.L['retainer_top']+.5,5)and hi==round(lo+3.8,5)
    assert z.S['ring_end']+z.S['ring_free_travel']<lo<hi<z.S['plug_length']-z.S['rear_land']
    assert f'band({lo}, {hi})'in (src/'twin/tray.py').read_text()
    h=meta['mount_geometry']['visual_dielectric_mm'];top=z.S['plug_length']
    optical_offset=.326+h-top
    assert abs(optical_offset+.314)<1.e-8
    f='twin/inhand.py';text=(src/f).read_text()
    assert text.count('(z>22.7)&(z<26.3)')==text.count('+.326*')==1
    s=text.replace('(z>22.7)&(z<26.3)',f'(z>{lo:.6f})&(z<{hi:.6f})').replace('+.326*',f'+({optical_offset:.6f})*')
    assert sum(a!=b for a,b in zip(s.splitlines(),text.splitlines()))==2
    with tempfile.TemporaryDirectory(dir=dest.parent)as tmp:
        b=Path(tmp)/'assembled'
        shutil.copytree(src,b,ignore=shutil.ignore_patterns('bin','*.so','__pycache__','*.log'))
        (b/'bin').mkdir(exist_ok=True);(b/f).write_text(s)
        for path in b.rglob('*'):
            if path.is_file() and path.relative_to(b)!=Path(f):assert sha(path)==sha(src/path.relative_to(b))
        meta['diff'][f]['output']=sha(b/f)
        meta['optical_shell']=dict(program=sha(Path(__file__)),reference=sha(src/'model_provenance.json'),
            exposed_interval_mm=[lo,hi],prior_interval_mm=[22.7,26.3],dielectric_mm=h,metal_tip_mm=top,
            original_ring_reading_offset_mm=.326,axial_reference_shift_mm=h-top,ring_reading_offset_mm=round(optical_offset,6),
            algorithm='unchanged L estimator, image acceptance and controller',parameters_only=True,
            differences=list(difflib.unified_diff(text.splitlines(),s.splitlines(),n=0,lineterm='')))
        (b/'model_provenance.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
        b.rename(dest)
    print(z.variant,lo,hi,round(optical_offset,7),sha(dest/'model_provenance.json'))
if __name__=='__main__':
    if not __debug__:raise SystemExit('requires checks')
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('prior',type=Path);p.add_argument('dest',type=Path);a=p.parse_args()
    apply(a.prior,a.dest)
