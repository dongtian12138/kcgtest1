"""R=0.010 mm is an isolated sensitivity test, not a new tuning value.
Use the complete loading and unloading branches from the local FE sample.
Only the one-hole force table is different. No change to the nominal files."""
import csv,json,hashlib,tempfile,shutil,argparse
import numpy as np
from pathlib import Path
from 整程核验 import record, D, line, csv_write, put
root=Path(__file__).resolve().parents[1];V=root/'验证'
def read(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(out):
 out.mkdir(exist_ok=True,parents=True)
 trial=root/'材料/局部回线/反肩圆角/尖角与圆角.csv'
 table=np.loadtxt(trial,delimiter=',',skiprows=1)
 original=D.src;cfg=D.Setup.for_build('A')
 ref=original/'lip_empty.csv';orig=np.loadtxt(ref,delimiter=',',skiprows=1);before=digest(ref)
 assert table.shape==(401,9) and np.max(abs(table[:,0]-orig[:,0]))<1.e-9
 assert max(abs(128*orig[:,1]-table[:,7]))<1.e-3 and max(abs(128*orig[:,3]-table[:,8]))<1.e-3
 entries=table[:,[0,1,2,3,4]].copy();entries[:,1:]/=128.
 # The repeat uses the same executable and exact time-varying input.
 base=read(V/'同轴/A_同轴.json')
 with tempfile.TemporaryDirectory()as td:
    td=Path(td)
    for f in ['rig.cpp','seal_ring.csv',cfg.shield_table+'.csv',cfg.pin_table+'.csv']:shutil.copyfile(original/f,td/f)
    np.savetxt(td/ref.name,entries,delimiter=',',header=ref.read_text().splitlines()[0],comments='',fmt='%.16g')
    try:
        D._tables.cache_clear();D.src=td
        o=record('A',hz=128000,tag='后缘圆角10微米',trace=out/'圆角力路')
        assert np.max(abs(D._tables(cfg.variant,cfg.shield_table,cfg.pin_table)[1]-entries))<1.e-9
    finally:D._tables.cache_clear();D.src=original
 assert digest(ref)==before and base['setup']==read(out/'圆角力路.json')['setup']
 x=np.load(V/'同轴/A_同轴.npz',allow_pickle=False);y=np.load(out/'圆角力路.npz',allow_pickle=False)
 assert np.array_equal(x['waveform'],y['waveform']) and np.array_equal(x['q0'],y['q0'])
 csv_write(out/'同输入圆角.csv',[line(v)for v in [base,o]])
 results=[]
 for name,t in [('尖角',base),('圆角10微米',o)]:
    results.append(dict(edge=name,preseat_Nm=t['preseat_peak_Nm'],hold_N=t['hold_min_shoulder_N'],post_Nm=t['postseat_peak_Nm'],unwind_Nm=t['start_peak_Nm'],
       lip_N=t['lip']['min_return_N'],lip_angle_deg=t['lip'].get('angle_deg'),lip_drive_Nm=t['lip'].get('drive_Nm'),rear_peak_count=len(t['loaded_reverse_ramps']),
       first_rear_deg=t['loaded_reverse_ramps'][0]['from_deg'],third_rear_deg=t['loaded_reverse_ramps'][2]['from_deg']if len(t['loaded_reverse_ramps'])>=3 else None,
       lows=int(t['loosen']['n']),complete=t['cycle_ok']))
 put(out/'圆角效应.json',dict(original_table_hash=before,trial_hash=digest(trial),cfg_unchanged=True,same_drive=True,same_state=True,results=results))
 print(results)
if __name__=='__main__':
 if not __debug__:raise RuntimeError('use assertions')
 p=argparse.ArgumentParser();p.add_argument('--dest',type=Path,required=True);run(p.parse_args().dest)
