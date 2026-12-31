"""Start the unchanged controller with the paired L camera terms installed
before both coarse perception and the later camera veto."""
from pathlib import Path
import os,sys,runpy,json
def main():
    assert __debug__
    model=Path(sys.argv[1]).resolve();assert model==Path.cwd()/'main.py'
    args=sys.argv[1:]
    mode=args[args.index('--condition')+1]
    protocol=json.loads((model.parent/'finish/protocol.json').read_text())
    row,=[x for x in protocol['inputs'].values()if x['tag']==mode]
    sys.path[:0]=[str(model.parent),str(model.parent/'finish')]
    from twin import sensor,tray,pair,proof
    assert tray.blocks is pair.blocks is sensor.blocks is proof.blocks
    if mode=='standard':assert sensor.blocks[mode]==tuple(row['camera'])
    sensor.blocks[mode]=tuple(row['camera'])
    print('camera_input',mode,json.dumps(row['camera']),flush=True)
    sys.argv=args;runpy.run_path(str(model),run_name='__main__')
if __name__=='__main__':main()
