"""once_eval.py — ONCE 冻结评测 (external_eval.evaluate 逐字语义)
--rows nightval : /dev/shm/e5/once/nightval (468, 官方 boxes_2d)
--rows fx       : /dev/shm/e5/once/fx × day 标签 (h 信号 = gate_probe 语义, 标签归一化 1:1 复用)
"""
import argparse
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path.home() / 'e5' / 'external_validation_campaign' / 'scripts'))
from external_eval import evaluate  # noqa: E402

D = Path('/dev/shm/e5/once')
EXT = ('.png', '.jpg', '.jpeg')


def rows_fx():
    lbl = D / 'day' / 'labels'
    out = []
    for p in sorted((D / 'fx').iterdir()):
        if p.suffix.lower() in EXT:
            t = lbl / (p.stem + '.txt')
            if t.exists():
                out.append((p, t))          # Path 对 — external_eval.load_gt 需要 .exists()
    return out


def rows_nightval():
    im, lb = D / 'nightval' / 'images', D / 'nightval' / 'labels'
    out = []
    for p in sorted(im.iterdir()):
        t = lb / (p.stem + '.txt')
        if t.exists():
            out.append((p, t))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', required=True, choices=('nightval', 'fx'))
    ap.add_argument('--weights', required=True)
    ap.add_argument('--tag', default='')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rows = rows_fx() if a.rows == 'fx' else rows_nightval()
    print(f'[{a.rows}] n={len(rows)}', flush=True)
    m = evaluate(a.weights, rows)
    r = {'tag': a.tag, 'rows': a.rows, 'n': len(rows),
         'ts': datetime.now().isoformat(timespec='seconds'),
         'hostname': platform.node(), 'weights': a.weights,
         'AP50': m.get('AP50'), 'per_class_AP50': m.get('per_class_AP50'),
         'gt_per_class': m.get('gt_per_class')}
    Path(a.out).write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1), flush=True)
    print('ONCE_EVAL_DONE', flush=True)