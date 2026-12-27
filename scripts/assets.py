#!/usr/bin/env python3
"""Download, verify and unpack isolated Baseline 4 records. Python standard library + zstd."""
from __future__ import annotations

import argparse
import csv
import hashlib
import http.client
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
INDEX = json.loads((ROOT / "assets.json").read_text(encoding="utf8"))
CASES = INDEX["cases"]
DEFAULT = "1864_uniform"
URL = f"https://github.com/{INDEX['project']}/releases/download/{INDEX['tag']}/"
CHUNK = 1024 * 1024


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def inventory():
    files = {name: {} for name in CASES}
    with (ROOT / "results/files.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            path = row["path"]
            check(Path(path).as_posix() == path and not path.startswith("/") and
                  ".." not in Path(path).parts and "\\" not in path, "非法清单路径")
            items = files[row["case"]]
            check(path not in items, "重复清单项")
            items[path] = (int(row["bytes"]), row["sha256"])
    for name, rec in CASES.items():
        check(len(files[name]) == rec["files"] and
              sum(value[0] for value in files[name].values()) == rec["expanded"] and
              files[name]["manifest.json"][1] == rec["manifest_sha256"], "索引与文件表不符 " + name)
    return files


def verify_file(path, item):
    check(path.is_file() and not path.is_symlink(), f"文件缺失或为链接 {path}")
    check(path.stat().st_size == item["size"] and digest(path) == item["sha256"],
          f"下载文件校验失败，请保留检查后移走并重下 {path}")


def fetch(item, cache, from_dir):
    name = item["name"]
    check(Path(name).name == name and name not in (".", ".."), "附件名异常")
    if from_dir is not None:
        result = from_dir / name
        verify_file(result, item)
        return result
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / name
    if dest.exists() or dest.is_symlink():
        verify_file(dest, item)
        return dest
    # Only an incomplete download belonging to this process family is resumable.
    part = dest.with_suffix(dest.suffix + ".part")
    check(not part.is_symlink(), f"拒绝写入链接 {part}")
    size = item["size"]
    for attempt in range(4):
        start = part.stat().st_size if part.exists() else 0
        if start >= size:
            break
        head = {"User-Agent": "kcgtest1-baseline4", "Accept-Encoding": "identity"}
        if start:
            head["Range"] = f"bytes={start}-"
        print(f"下载 {name}   {start / 1e6:.1f}/{size / 1e6:.1f} MB", flush=True)
        try:
            with urllib.request.urlopen(urllib.request.Request(URL + name, headers=head),
                                        timeout=90) as response:
                if response.status == 206:
                    expected = f"bytes {start}-"
                    check(response.headers.get("Content-Range", "").startswith(expected),
                          "服务器未返回请求的分段")
                    mode = "ab"
                else:
                    check(response.status == 200, f"HTTP {response.status}")
                    mode = "wb"  # Host ignored Range, restart this partial download.
                    start = 0
                with part.open(mode) as file:
                    while chunk := response.read(CHUNK):
                        check(file.tell() + len(chunk) <= size, "返回内容大于清单记录")
                        file.write(chunk)
            if part.stat().st_size == size:
                break
        except (urllib.error.URLError, http.client.IncompleteRead, OSError) as exc:
            if attempt == 3 or getattr(exc, "code", 0) in (401, 403, 404):
                raise
            time.sleep(2 ** attempt)
    verify_file(part, item)
    check(not dest.exists(), "下载期间同名文件已出现")
    part.rename(dest)
    return dest


def verify_case(path, items):
    check(path.is_dir() and not path.is_symlink(), f"找不到记录目录 {path}")
    actual = set()
    for f in path.rglob("*"):
        check(not f.is_symlink(), f"记录中存在链接 {f}")
        if f.is_file():
            actual.add(f.relative_to(path).as_posix())
    check(actual == set(items), f"记录文件集合变化 {path}，差异 {sorted(actual ^ set(items))[:4]}")
    for key, (size, sha) in items.items():
        f = path / key
        check(f.stat().st_size == size and digest(f) == sha, f"记录已改变 {f}")
    signed = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    check({k: v[1] for k, v in items.items() if k != "manifest.json"} == signed,
          "原始 manifest.json 和发布清单不符")


def unpack(source, path, items):
    check(shutil.which("zstd"), "请先安装 zstd")
    path.parent.mkdir(parents=True, exist_ok=True)
    name = path.name
    with tempfile.TemporaryDirectory(prefix=".unpacking-", dir=path.parent) as staging:
        folder = Path(staging) / name
        folder.mkdir()
        pending = dict(items)
        with subprocess.Popen(["zstd", "-qd", "-c", "--", str(source)],
                              stdout=subprocess.PIPE) as decoder:
            try:
                with tarfile.open(fileobj=decoder.stdout, mode="r|", bufsize=CHUNK) as stream:
                    for member in stream:
                        if member.isdir():
                            continue
                        prefix = name + "/"
                        key = member.name.removeprefix(prefix)
                        check(member.isfile() and member.name.startswith(prefix) and key in pending,
                              f"未列明或重复的文件 {member.name}")
                        size, _ = pending.pop(key)
                        check(member.size == size, f"长度不符 {key}")
                        target = folder / key
                        target.parent.mkdir(exist_ok=True, parents=True)
                        with stream.extractfile(member) as inp, target.open("xb") as out:
                            shutil.copyfileobj(inp, out, length=CHUNK)
                while decoder.stdout.read(CHUNK):
                    pass
                check(decoder.wait() == 0 and not pending, "数据解压失败或记录不全")
            finally:
                if decoder.poll() is None:
                    decoder.kill()
        verify_case(folder, items)
        check(not path.exists() and not path.is_symlink(), f"目标已存在 {path}")
        folder.rename(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="案例名，例如 1864_uniform 或 2034_edge")
    parser.add_argument("--all", action="store_true", help="八例、十份回放、视频和独立程序")
    parser.add_argument("--media", action="store_true", help="下载当版和早期回放，以及 MP4")
    parser.add_argument("--from-dir", type=Path, help="直接使用目录内的附件，不访问网络")
    parser.add_argument("--out", type=Path, default=ROOT / "data", help="默认写入仓库下 data/")
    parser.add_argument("--verify-only", action="store_true", help="只核对已解开的案例，不下载")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list:
        for name, item in CASES.items():
            print(f"{name:23s} {item['size'] / 1e6:6.1f} MB   {item['outcome']}")
        return
    if args.all and args.names:
        parser.error("选择 --all 或指定单个或多个编号")
    if args.verify_only and (args.media or args.from_dir):
        parser.error("--verify-only 只读取本地已解压的案例")
    chosen = list(CASES) if args.all else args.names or ([] if args.media else [DEFAULT])
    if any(k not in CASES for k in chosen):
        parser.error("未知案例，使用 --list 查询")
    files = inventory()
    cache = args.out / "downloads"
    for name in chosen:
        target = args.out / "cases" / name
        if args.verify_only or target.exists() or target.is_symlink():
            verify_case(target, files[name])
        else:
            src = fetch(CASES[name], cache, args.from_dir)
            unpack(src, target, files[name])
        print(f"记录校验通过 {name}，共 {len(files[name])} 个文件  {target}", flush=True)
    if not args.verify_only and (args.all or args.media):
        for name, item in INDEX["extras"].items():
            if args.all or name.endswith((".mp4", ".html")) or name == "replays-seven.zip":
                src = fetch(item, cache, args.from_dir)
                print("附件校验通过", src)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, tarfile.TarError, subprocess.SubprocessError) as exc:
        sys.exit(f"无法完成数据核对  {exc}")
