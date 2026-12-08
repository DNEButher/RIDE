"""once_census.py — ONCE 标注普查: 夜间场景规模 + 逐类逐相机框数 + 尺寸剖面

产物 = 门控三信号的纸面预判原料:
  s (稀缺度): 夜间 train 各类有效框数 (cam01, 全坐标 > 0)
  视口/尺寸: Cyclist/Pedestrian 框宽高分布 (决定 SPIN 尺度墙可行性)
  split 结构: 每 period 的场景数/帧数 (train/val/test)
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('E:/work/data/3D_infos/x/data')
CAMS = ['cam01', 'cam03', 'cam05', 'cam06', 'cam07', 'cam08', 'cam09']

split_of = {}
for sid in ('000027', '000028', '000201', '000112'):
    split_of[sid] = 'val'
for sid in ('000034', '000077', '000168', '000200', '000273', '000275',
            '000303', '000318', '000322', '000334'):
    split_of[sid] = 'test'

periods = {}
per_cam_valid = defaultdict(Counter)     # (split,period) -> per cam valid box count (all classes)
per_class_cam = defaultdict(Counter)     # (split,period,cam) -> per class count
sizes = defaultdict(list)                # (period, cam, cls) -> [(w,h)] Cyclist/Pedestrian only
frames_per_period = defaultdict(int)     # (split,period) -> n frames with annos

for jd in sorted(ROOT.iterdir()):
    if not jd.is_dir():
        continue
    sid = jd.name
    split = split_of.get(sid, 'train')
    d = json.loads((jd / f'{sid}.json').read_text())
    per = d['meta_info']['period']
    periods.setdefault(split, Counter())[per] += 1
    nf = 0
    for f in d['frames']:
        ann = f.get('annos')
        if not ann or not ann.get('names'):
            continue
        nf += 1
        names = ann['names']
        b2 = ann['boxes_2d']
        for cam in CAMS:
            boxes = b2.get(cam)
            if not boxes:
                continue
            key_pc = (split, per, cam)
            for nm, bx in zip(names, boxes):
                x1, y1, x2, y2 = bx
                if x1 < 0 or y1 < 0:
                    continue
                per_cam_valid[(split, per)][cam] += 1
                per_class_cam[key_pc][nm] += 1
                if nm in ('Cyclist', 'Pedestrian'):
                    sizes[(per, cam, nm)].append((x2 - x1, y2 - y1))
    frames_per_period[(split, per)] += nf
    print(f'{sid} split={split} period={per} frames={len(d["frames"])} anno_frames={nf}',
          flush=True)

print('\n=== scenes per (split, period) ===')
for k in sorted(periods):
    print(k, dict(periods[k]))

print('\n=== anno frames per (split, period) ===')
for k in sorted(frames_per_period):
    print(k, frames_per_period[k])

print('\n=== valid boxes per cam, train ===')
for k in sorted(per_cam_valid):
    if k[0] == 'train':
        print(k[1], dict(per_cam_valid[k]))

print('\n=== per-class counts cam01 ===')
for k in sorted(per_class_cam):
    if k[2] == 'cam01':
        print(k, dict(per_class_cam[k]))

print('\n=== Cyclist/Pedestrian size stats (cam01, train+val) ===')
for k in sorted(sizes):
    if k[1] != 'cam01':
        continue
    ws = sorted(w for w, h in sizes[k])
    hs = sorted(h for w, h in sizes[k])
    n = len(ws)
    if n:
        print(k, 'n=', n,
              'w_med=%.0f w_p10=%.0f w_p90=%.0f h_med=%.0f' % (
                  ws[n // 2], ws[int(n * .1)], ws[int(n * .9)], hs[n // 2]))

out = {
    'periods': {f'{k[0]}|{k[1]}': v for k, v in periods.items()},
    'frames_per_period': {f'{k[0]}|{k[1]}': v for k, v in frames_per_period.items()},
    'per_class_cam01': {f'{k[0]}|{k[1]}': dict(v) for k, v in per_class_cam.items() if k[2] == 'cam01'},
}
Path('once_census.json').write_text(json.dumps(out, indent=1))
print('\nCENSUS_DONE')