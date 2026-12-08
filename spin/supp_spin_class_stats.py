"""supp_spin_class_stats.py — SPIN 多类化前置: 三个按类参数的纯域统计 (零 GPU)

per-class 参数 (bicycle 版来历 → 通用化, 全部域统计非调参):
  ① 日域框池: labels_day 按类, 小目标窗口 h_px∈[20,64] (×2 后 40-128 落假定
     可画区, 同 bicycle B2) → 每类池大小 + h/aspect 分布 = 剂量可行性
  ② 位置先验: fx 真框按类 cx/cy 分位 (p5/p50/p95) → 采样范围 (替代 bicycle
     手拍的 cx∈[.15,.85], cy∈[.50,.88])
  ③ δr: fx 图上该类小框 (h_px≤64) 周边 128×72 相对亮度中位
     (bicycle −0.0441 的逐类重做)
判读: day_small_n≥1500 = 剂量可行 (bicycle 用 2000 框池); fx_small_n≥30 =
δr 可信; 否则标 POOL_THIN / DR_THIN。
只读不生成; 探针用本统计的粗参数测可画性, 正式生成前按探针精化。
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

S2_BOX = Path('/dev/shm/e5/fsda_supp/r3v2/s2_diff/per_box.csv')
FX_IMG = Path('/dev/shm/e5/k7x1fx/images/train')
LBL_DAY = Path('/home/njupt004/e5/labels_day')
W, H, W0, H0 = 768, 432, 1280, 720
CLASSES = ['person', 'bicycle', 'car', 'bus', 'truck']
SMALL = (20.0, 64.0)  # h_px 窗口 (原尺度; ×2 后 40-128)
MAX_IMG = 250  # δr 读图上限


def gray(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def crop_region(arr, cx, cy, w, h):
    """同 paste2kb_gen: 相对坐标 → resize 图 (W×H) 上的 clamp 裁块"""
    hh, ww = arr.shape[:2]
    bw, bh = max(int(w * ww), 8), max(int(h * hh), 8)
    x0 = max(min(int((cx - w / 2) * ww), max(ww - bw, 0)), 0)
    y0 = max(min(int((cy - h / 2) * hh), max(hh - bh, 0)), 0)
    return arr[y0:y0 + bh, x0:x0 + bw]


def selftest():
    # crop_region 走真实代码路径: 边界 clamp + 尺寸下限 (v1 教训: 断言必须
    # 打在实际函数上, 不做算术恒真式)
    a = np.random.rand(H, W, 3).astype(np.float32)
    for cx, cy in ((.5, .5), (0.0, 1.0), (1.0, 0.0), (.02, .98)):
        r = crop_region(a, cx, cy, 128 / W, 72 / H)
        assert r.shape[0] > 0 and r.shape[1] > 0 and r.ndim == 3
        assert r.shape[1] <= 128 + 2 and r.shape[0] <= 72 + 2, r.shape
    # 灰度常数图 → 区域相对亮度 = 0
    c = np.full((H, W, 3), 0.3, np.float32)
    assert abs(float(gray(crop_region(c, .5, .5, 128 / W, 72 / H)).mean()) - 0.3) < 1e-6
    print('[selftest] OK')


def q(v, p):
    return float(np.percentile(np.asarray(v), p)) if len(v) else None


def main():
    # ① day 池按类 (全扫)
    day_h = defaultdict(list)
    day_small = defaultdict(int)
    day_asp = defaultdict(list)
    for p in sorted(LBL_DAY.glob('*.txt')):
        for line in p.read_text().strip().splitlines():
            t = line.split()
            if len(t) < 5:
                continue
            c = int(float(t[0]))
            _, _, w, h = map(float, t[1:5])
            hp = h * H0
            day_h[c].append(hp)
            day_asp[c].append((w * W0) / max(hp, 1e-6))
            if SMALL[0] <= hp <= SMALL[1]:
                day_small[c] += 1
    print(f'[day] scanned, total boxes/c: '
          + ', '.join(f'{CLASSES[c]}={len(day_h[c])}' for c in range(5)),
          flush=True)

    # ② fx 真框按类 + ③ δr 小框
    by = defaultdict(list)
    with open(S2_BOX) as f:
        for row in csv.reader(f):
            if row[0] == 'stem':
                continue
            by[row[0]].append((int(row[1]), *[float(v) for v in row[2:6]]))

    fx_pos = defaultdict(lambda: defaultdict(list))  # c -> {cx:[], cy:[]}
    fx_small = defaultdict(int)
    fx_h = defaultdict(list)
    dr_stems = defaultdict(set)
    for stem, boxes in by.items():
        for cls, cx, cy, w, h in boxes:
            fx_pos[cls]['cx'].append(cx)
            fx_pos[cls]['cy'].append(cy)
            hp = h * H0
            fx_h[cls].append(hp)
            if hp <= SMALL[1]:
                fx_small[cls] += 1
                if len(dr_stems[cls]) < MAX_IMG:
                    dr_stems[cls].add(stem)

    # δr: 每类各自读图 (去重 stem, 各类上限 MAX_IMG 张)
    dr = {}
    for c in range(5):
        regs = []
        for stem in sorted(dr_stems[c])[:MAX_IMG]:
            f = FX_IMG / f'{stem}.png'
            if not f.exists():
                continue
            im = Image.open(f).convert('RGB').resize((W, H), Image.BILINEAR)
            arr = np.asarray(im, dtype=np.float32) / 255.0
            gimg = float(gray(arr).mean())
            for cls, cx, cy, w, h in by[stem]:
                if cls == c and h * H0 <= SMALL[1]:
                    reg = crop_region(arr, cx, cy, 128 / W, 72 / H)
                    regs.append(float(gray(reg).mean()) - gimg)
        dr[c] = (float(np.median(regs)) if len(regs) >= 5 else None, len(regs))
        print(f'[dr] {CLASSES[c]}: med={dr[c][0]} n={dr[c][1]}', flush=True)

    out = {}
    for c in range(5):
        n, dnn = dr[c]
        row = {
            'day_n': len(day_h[c]),
            'day_small_n': day_small[c],
            'day_h_p50': round(q(day_h[c], 50), 1) if day_h[c] else None,
            'day_asp_p50': round(q(day_asp[c], 50), 2) if day_asp[c] else None,
            'fx_n': len(fx_h[c]),
            'fx_small_n': fx_small[c],
            'fx_h_p50': round(q(fx_h[c], 50), 1) if fx_h[c] else None,
            'dr': round(n, 4) if n is not None else None,
            'dr_n': dnn,
            'cx_p5_p50_p95': [round(q(fx_pos[c]['cx'], p), 3)
                              for p in (5, 50, 95)],
            'cy_p5_p50_p95': [round(q(fx_pos[c]['cy'], p), 3)
                              for p in (5, 50, 95)],
        }
        row['flags'] = (('POOL_THIN ' if row['day_small_n'] < 1500 else '')
                        + ('DR_THIN' if dnn < 30 else '')).strip() or 'OK'
        out[CLASSES[c]] = row
    dst = Path('/dev/shm/e5/fsda_supp/r3v3/spin_class_stats.json')
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), flush=True)
    print(f'[spin_class_stats] DONE -> {dst}', flush=True)


if __name__ == '__main__':
    if '--selftest' in sys.argv:
        selftest()
    else:
        main()