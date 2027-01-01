"""Read only. Requires no installed numerical packages. Unlisted files (e.g.
newly created local results and viewer caches) are not included in this check."""
from pathlib import Path
import hashlib,sys
root=Path(__file__).resolve().parents[1]
def main():
    index=root/'文件清单.sha256'
    failed=0;seen=set();nbytes=0
    if not index.is_file():raise FileNotFoundError('未找到根目录的文件清单.sha256')
    for s in index.read_text(encoding='utf-8').splitlines():
        key,name=s.split('  ',1)
        p=Path(name)
        if len(key)!=64 or name in seen or p.is_absolute() or '..' in p.parts:
            raise ValueError('无效清单记录 '+name)
        seen.add(name);f=root/p
        if not f.is_file():
            print('文件缺失',name);failed+=1;continue
        h=hashlib.sha256()
        with f.open('rb')as stream:
            for chunk in iter(lambda:stream.read(4*1024*1024),b''):
                h.update(chunk);nbytes+=len(chunk)
        if h.hexdigest()!=key:print('内容已变化',name);failed+=1
    print('校验文件',len(seen),'合计字节',nbytes,'未通过',failed)
    if not seen or failed:sys.exit(1)
if __name__=='__main__':main()
