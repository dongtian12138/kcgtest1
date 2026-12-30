"""Diagnostic only. Change the flank split in a temporary unloaded J599 trial.
Keep the driven handle, real thread, washer, shell and force bounds otherwise
identical. No temporary fixture can be substituted for the nominal CAD release.
"""
import argparse,tempfile,shutil,json,sys,hashlib,csv
from pathlib import Path
from 同轴转动 import run,home,read,sha
def main(build,out):
    meta=read(build/'model_provenance.json')
    if meta['target']!='A' or 'tangential'not in meta.get('valley',''):
        raise ValueError('supply the default J599 A build')
    files=[build/key for key in ('physics/mate_tables.hpp','physics/coupling.hpp','finish/socket.bin','data/grasp.xml')]
    before=[sha(f)for f in files]
    out.mkdir(parents=True,exist_ok=True)
    for label,fraction in [('equal',.5),('mirrored',.21)]:
        with tempfile.TemporaryDirectory()as tmp:
            site=Path(tmp);source=build/'physics'
            for name in ('control','finish','data','model_provenance.json'):
                (site/name).symlink_to(build/name)
            (site/'physics').mkdir()
            for f in source.iterdir():
                target=site/'physics'/f.name
                if f.name!='mate_tables.hpp':
                    target.symlink_to(f);continue
                text=f.read_bytes()
                expected=b'inline constexpr double ramp = 0.79;'
                new=f'inline constexpr double ramp = {fraction};'.encode()
                assert text.count(expected)==1
                target.write_bytes(text.replace(expected,new))
                assert hashlib.sha256(target.read_bytes().replace(new,expected)).hexdigest()==before[0]
            print('fraction',fraction,flush=True)
            run(site,[30720],out/label,False)
            (out/label/'条件.json').write_text(json.dumps(dict(model='A',case=label,positive_flank_fraction=fraction,cam_height_mm=.25,
               changed='one parameter in condensed face gear model only',nominal_sha=before[0],sensitivity_sha=sha(site/'physics/mate_tables.hpp')),indent=2))
    assert before==[sha(f)for f in files]
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('build',type=Path)
    p.add_argument('--out',type=Path,default=home/'验证/静摩擦/齿形')
    args=p.parse_args();main(args.build.resolve(),args.out.resolve())
