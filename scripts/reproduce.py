#!/usr/bin/env python3
"""Recreate a selected run, or review the sealed records without resimulating."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import os

sys.dont_write_bytecode = True
from assets import CASES, DEFAULT, ROOT, digest, inventory, verify_case

SIM = ROOT / "assembly"


def load(file):
    return json.loads(file.read_text(encoding="utf8"))


def run(*args,trace=None):
    env=os.environ.copy()
    for k in ('B4_M2_TRACE','KCG_ORIGINAL','CONNECTOR_TRACE'):env.pop(k,None)
    if trace:env['B4_M2_TRACE']=str(trace)
    subprocess.run(["bash", *map(str, args)], cwd=SIM, check=True, env=env)


def ensure_sources(sample):
    for key, want in sample["source"].items():
        path = (SIM / key).resolve()
        if not path.is_relative_to(SIM) or not path.is_file() or digest(path) != want:
            raise ValueError("与发布时模拟源码不符 " + key + "。探索性改动请使用 assembly/run.sh。")


def compare(folder, case, original, recorded):
    """Report different levels of agreement, never accept by a loose depth tolerance."""
    result = load(folder / "result.json")
    meta = load(folder / "input.json")
    expected = load(original / "result.json")
    config = load(original / "input.json")
    keys = ("policy", "source", "scene", "settings", "sub", "reuse", "branch", "entry_only", "from_grasp")
    unequal = [key for key in keys if meta[key] != config[key]]
    if unequal:
        raise ValueError("输入不同，请检查 " + ", ".join(unequal))
    fields = ["pickup/depth.npz", "pickup/coordinates.npz", "start/packets.npz",
              "start/poses.npy", "start/carry.npz", "finish/trajectory.csv.poses",
              "finish/trajectory.csv.ticks", "finish/trajectory.csv.forces",
              "finish/trajectory.csv.mesh", "finish/m2_steps.f64", "finish/trajectory.csv.policy", "finish/phases.csv", "path.npz"]
    tests = {k: (folder / k).is_file() and digest(folder / k) == recorded[k][1] for k in fields}
    print(f"\n{case}    归档 → 本次")
    for key in ("outcome", "steps", "handoff_mm", "n_turns", "net_nut_deg", "final_depth_mm"):
        print(f"{key:18s}  {expected.get(key)} → {result.get(key)}")
    for key in ("stop_normal_sum_N", "thread_normal_sum_N", "hand_contact_steps"):
        print(f"{key:18s}  {expected['hold'][key]} → {result.get('hold', {}).get(key)}")
    a, b = (dict(x) for x in (expected, result))
    for obj in (a, b):
        obj.pop("finish_wall_s", None)
    same_outcome = result.get("outcome") == expected.get("outcome")
    same_report = a == b
    print("分类相同", same_outcome, "物理结果字段相同（忽略耗时）", same_report,
          "关键文件逐字节一致", sum(tests.values()), "/", len(fields))
    if not all(tests.values()):
        print("不同或缺失的文件", ", ".join(k for k, same in tests.items() if not same))
    return same_outcome and same_report and all(tests.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["check", "view", "run", "compare"],
                    help="check 验证原始记录，view 从原始记录生成回放，run 从托盘重算，compare 比对本机重算")
    ap.add_argument("names", nargs="*", help="默认 1864_uniform，支持多个例子")
    ap.add_argument("--all", action="store_true", help="串行处理八例")
    ap.add_argument("--data", type=Path, default=ROOT/"data", help="原始归档根目录，包含 cases/")
    ap.add_argument("--runs", type=Path, default=ROOT/"runs", help="重算时在这里按案例名建立子目录")
    ap.add_argument("--views", type=Path, default=ROOT/"views", help="回放 HTML 输出目录")
    args = ap.parse_args()
    if args.all and args.names:
        ap.error("--all 不能同时指定案例名")
    names = list(CASES) if args.all else (args.names or [DEFAULT])
    if len(set(names)) != len(names) or not all(n in CASES for n in names):
        ap.error("重复或未知的案例，请看 python3 scripts/assets.py --list")
    files = inventory()
    different = []
    for name in names:
        entry = CASES[name]
        case = (args.data / "cases").resolve() / name
        fresh = (args.runs / name).resolve()
        reference = ROOT / "results" / "选例" / name
        print(f"\n>>> {name}  {args.action}", flush=True)
        if args.action in ("check", "view"):
            verify_case(case, files[name])
            if args.action == "view":
                html = (args.views / f"{name}.html").resolve()
                html.parent.mkdir(parents=True, exist_ok=True)
                if html.exists():
                    raise FileExistsError(f"回放已存在，请选择其他 --views 目录 {html}")
                subprocess.run([str(SIM / ".venv/bin/python") if (SIM/".venv/bin/python").is_file() else sys.executable, "-B", str(ROOT/"scripts/replay.py"), str(case), str(html)], check=True)
            else:
                run("run.sh", "--verify", case)
            continue
        if fresh.is_relative_to((args.data / "cases").resolve()):
            raise ValueError("请把新运行放在原始记录目录外")
        if args.action == "run":
            if fresh.exists():
                raise FileExistsError(f"已有结果不覆盖，请选择新的 --runs 目录 {fresh}")
            ensure_sources(load(reference / "input.json"))
            run("run.sh", "--sub", "4", "--policy", "D", "--id", entry["id"], "--supply", entry["supply"],
                "--settings", SIM / entry["profile"], "--out", fresh,trace=fresh/"finish/m2_steps.f64")
        run("run.sh", "--verify", fresh)
        if not compare(fresh, name, reference, files[name]):
            different.append(name)
    if different:
        print("存在复现差异，结果已经保留，请分阶段查验", ", ".join(different), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"任务未完成  {exc}")
