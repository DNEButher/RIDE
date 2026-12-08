"""gate_probe.py — RIDE 适用性门控回溯验证 (零训练, 纯 eval)

三信号 (与论文 5.3(2) 三条件一一对应):
  s_c  稀缺度   = ref 训练标签逐类框数 (直接数)
  q_c  质量探针 = SPIN 注入批 verify_rate (gen_summary.json 回读)
  h_c  余量代理 = Arm-A 参考模型 × 本域 fx 渲染 (继承白天标签) 的逐类 AP50
                 —— 免夜间标注: 标签从白域继承, 渲染器是 RIDE 自己的 Stage I

门控规则 v1: 对类 c 点火 SPIN ⟺ q_c >= 0.5 且 h_c <= 0.5
回溯判据: BDD → fire (实测 +1.27/+3.71) / exd nc acdc nod → decline (实测 零/负)
判决性案例: NOD bicycle (q=.83 高, 实测 -.93) 必须被 h 拦下

协议一致性: 每域 = Arm-A 模型 × 自身 train 的 fx 渲染, 同等"见过日版/原版"污染水平。
evaluate() 逐字 import 冻结 external_eval.py (conf .001 / nms .6 / imgsz 1280 /
max_det 300 / greedy argmax / all-point AP)。
"""
import json
import sys
import platform
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path.home() / 'e5' / 'external_validation_campaign' / 'scripts'))
from external_eval import evaluate, CLS  # noqa: E402

Q_THR = 0.5
H_THR = 0.5
EXT = ('.png', '.jpg', '.jpeg')
E5 = Path.home() / 'e5'
FI = '/dev/shm/e5/fsda_indomain'
OUT = Path('/dev/shm/e5/fsda_supp/gate_probe')

DOMS = {
    'bdd': dict(
        fx='/dev/shm/e5/fx7k/images/train', lbl='/dev/shm/e5/fx7k/labels/train',
        ref_lbl='/dev/shm/e5/k7/labels/train',
        w=[E5 / 'runs/ft_k7/weights/last.pt', E5 / 'runs/ft_k7/weights/best.pt'],
        gen='/dev/shm/e5/r3v3_spin_mcls/gen_summary.json',
        gain={'pooled': 1.27, 'bicycle': 3.71}, gain_note='3-seed C-B'),
    'exd': dict(
        fx=f'{FI}/exdark/fx', lbl=f'{FI}/exdark/exdarkB/labels/train',
        ref_lbl='/dev/shm/e5/exdark_ref/labels/train',
        w=[E5 / 'runs/ft_exdA_s42/weights/last.pt'], gen='/dev/shm/e5/ride_xval/spin_exdark/gen_summary.json',
        gain={'pooled': 0.05}, gain_note='3-seed C-B'),
    'nc': dict(
        fx=f'{FI}/nightcity/fx', lbl=f'{FI}/nightcity/nightcityB/labels/train',
        ref_lbl=f'{FI}/nightcity/nc_ref/labels/train',
        w=[E5 / 'runs/ft_ncA_s42/weights/last.pt'], gen='/dev/shm/e5/ride_xval/spin_nightcity/gen_summary.json',
        gain={'pooled': 0.37}, gain_note='3-seed C-B'),
    'acdc': dict(
        fx=f'{FI}/acdc/fx', lbl=f'{FI}/acdc/acdcB/labels/train',
        ref_lbl=f'{FI}/acdc/acdc_ref/labels/train',
        w=[E5 / 'runs/ft_acdcA_s42/weights/last.pt'], gen='/dev/shm/e5/ride_xval/spin_acdc/gen_summary.json',
        gain={'pooled': 0.37}, gain_note='3-seed C-B'),
    'nod': dict(
        fx='/dev/shm/e5/nod/rx/fx', lbl='/dev/shm/e5/nod/rx/nodB/labels/train',
        ref_lbl='/dev/shm/e5/nod/ref/labels/train',
        w=[E5 / 'runs/ft_nodA_s42/weights/last.pt'], gen='/dev/shm/e5/nod/rx/spin_nod/gen_summary.json',
        gain={'pooled': -1.14}, gain_note='s42 C-B'),
}


def pick_weight(cands):
    for c in cands:
        if c.exists():
            return c
    raise FileNotFoundError(cands)


def count_boxes(ref_lbl):
    n = {c: 0 for c in CLS}
    for p in Path(ref_lbl).glob('*.txt'):
        for line in p.read_text().splitlines():
            line = line.strip()
            if line:
                cid = int(float(line.split()[0]))
                if 0 <= cid < len(CLS):
                    n[CLS[cid]] += 1
    return n


def read_verify(gp):
    q = {}
    p = Path(gp)
    if p.exists():
        for k, v in json.loads(p.read_text()).items():
            if isinstance(v, dict) and 'verify_rate' in v:
                q[k] = round(float(v['verify_rate']), 4)
    return q


def probe(name, d):
    fx_dir = Path(d['fx'])
    imgs = sorted(p for p in fx_dir.iterdir() if p.suffix.lower() in EXT)
    lbl_dir = Path(d['lbl'])
    rows, miss = [], 0
    for im in imgs:
        hit = None
        for c in (lbl_dir / (im.stem + '__fx.txt'), lbl_dir / (im.stem + '.txt')):
            if c.exists():
                hit = c
                break
        if hit:
            rows.append((im, hit))
        else:
            miss += 1
    print(f'[{name}] fx={len(imgs)} matched={len(rows)} miss={miss}', flush=True)
    w = pick_weight(d['w'])
    m = evaluate(str(w), rows)
    out = {
        'domain': name, 'ts': datetime.now().isoformat(timespec='seconds'),
        'hostname': platform.node(),
        'n_fx': len(imgs), 'n_rows': len(rows), 'label_miss': miss,
        'weights': str(w),
        'semantics': 'external_eval.evaluate verbatim; h = Arm-A on own fx renders (inherited labels)',
        'gain_CmB': d['gain'], 'gain_note': d['gain_note'],
        's_boxes_train': count_boxes(d['ref_lbl']),
        'q_verify': read_verify(d['gen']),
        'h_per_class_AP50': m.get('per_class_AP50'),
        'h_pooled_AP50': m.get('AP50'),
        'gt_per_class': m.get('gt_per_class'),
        'gate': {'Q_THR': Q_THR, 'H_THR': H_THR},
    }
    return out


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    for nm in (sys.argv[1:] or list(DOMS)):
        r = probe(nm, DOMS[nm])
        (OUT / f'gate_{nm}.json').write_text(json.dumps(r, indent=1))
        h = {k: round(v, 3) for k, v in (r['h_per_class_AP50'] or {}).items()}
        print(f"[{nm}] h_pooled={r['h_pooled_AP50']:.4f} h={h} s={r['s_boxes_train']} q={r['q_verify']}", flush=True)
    print('GATE_PROBE_DONE', flush=True)