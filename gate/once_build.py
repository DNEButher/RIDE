"""once_build.py — ONCE cam01 → YOLO 数据集组装 (日训 + 夜评)

产物:
  out/day/images/<scene>_<frame>.jpg + out/day/labels/*.txt   (6 train 场景全部标注帧)
  out/nightval/images + labels                                (val 场景 000201 夜间)
  manifest.json (逐类框数 = 门控 s 信号原料)

类映射 (external_eval.CLS 冻结序): Pedestrian->person(0) Cyclist->bicycle(1)
                                   Car->car(2) Bus->bus(3) Truck->truck(4)
"""
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

IMG_ROOT = Path('E:/work/data/3D_images/x/data')
ANN_ROOT = Path('E:/work/data/3D_infos/x/data')
OUT = Path('E:/work/data/once_yolo')
CMAP = {'Pedestrian': 0, 'Cyclist': 1, 'Car': 2, 'Bus': 3, 'Truck': 4}
TRAIN_SCENES = ['000076', '000080', '000092', '000104', '000113', '000121']
VAL_NIGHT = ['000201']
from PIL import Image
W, H = Image.open(next((IMG_ROOT / TRAIN_SCENES[0] / 'cam01').glob('*.jpg'))).size
print('img size:', W, H, flush=True)


def build(scenes, split):
    idir = OUT / split / 'images'
    ldir = OUT / split / 'labels'
    idir.mkdir(parents=True, exist_ok=True)
    ldir.mkdir(parents=True, exist_ok=True)
    cls_boxes = Counter()
    n_img = n_empty = n_miss = 0
    for sid in scenes:
        d = json.loads((ANN_ROOT / sid / f'{sid}.json').read_text())
        for f in d['frames']:
            ann = f.get('annos')
            if not ann or not ann.get('names'):
                continue
            fid = f['frame_id']
            src = IMG_ROOT / sid / 'cam01' / f'{fid}.jpg'
            if not src.exists():
                n_miss += 1
                continue
            lines = []
            for nm, bx in zip(ann['names'], ann['boxes_2d'].get('cam01', [])):
                x1, y1, x2, y2 = bx
                if x1 < 0 or y1 < 0:
                    continue
                x1, x2 = max(0.0, min(x1, W)), max(0.0, min(x2, W))
                y1, y2 = max(0.0, min(y1, H)), max(0.0, min(y2, H))
                w, h = x2 - x1, y2 - y1
                if w < 2 or h < 2:
                    continue
                cid = CMAP[nm]
                lines.append(f'{cid} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} '
                             f'{w / W:.6f} {h / H:.6f}')
                cls_boxes[nm] += 1
            stem = f'{sid}_{fid}'
            shutil.copy2(src, idir / f'{stem}.jpg')
            (ldir / f'{stem}.txt').write_text('\n'.join(lines))
            n_img += 1
            if not lines:
                n_empty += 1
        print(f'  {sid} done', flush=True)
    return dict(n_img=n_img, n_empty_lbl=n_empty, n_missing_img=n_miss,
                boxes=dict(cls_boxes))


print('== day train ==', flush=True)
day = build(TRAIN_SCENES, 'day')
print('== night val ==', flush=True)
nv = build(VAL_NIGHT, 'nightval')
man = {'W': W, 'H': H, 'day': day, 'nightval': nv,
       'ts': '2026-11-27', 'src': 'ONCE cam01, official boxes_2d, frames with annos only'}
(OUT / 'manifest.json').write_text(json.dumps(man, indent=1))
print(json.dumps(man, indent=1))
print('BUILD_DONE')