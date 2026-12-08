"""supp_spin_mcls_gen.py — SPIN 多类批量: bus 1k + truck 1k (按类参数 B2 配方)

用户 11-18 指令: 跳过独立探针裁决直接上量出检测 AP (教训 = Plan 2 探针
③④ 挂门差点误杀可行路线)。QC = 计量 + 软熔断: 每类首 20 张 verify<0.10
(全废级) 才停, 0.1~0.5 只警告继续; 几何护栏 h_px∈[40,128] 逐张硬断言
(v1 压扁批教训: 真护栏 = 产物回读, 且分类器考官抓不到几何漂移)。

按类参数 (全部域统计零调参, spin_class_stats.json + 脚本内小框位置先验重算):
  δr: bus −0.0011 / truck +0.0018 (类依赖: 大车车体反光, 不偏暗)
  day 池: labels_day 该类 h_px∈[20,64] (×2 后 40-128 落假定可画区)
  位置先验: per_box.csv 该类小框 (h≤64px) cx/cy p5–p95 截断 + 边距
  (小框重算而非全量分位: 全量含大框会偏远处)
person/car 不注 (fx 域框 12.7k/76k 不稀缺, 定律 13 边际为零)。
输出: /dev/shm/e5/r3v3_spin_mcls/{images,labels}/{stem}p{cls}.{jpg,txt}
预注册 (链头): pooled 倒退≤0.6pp 硬护栏; 类级 Δ = 方向性观察不入统计门
(单种子, §五c 类级种子分辨力 ±2~3pp)。
"""
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, '/home/njupt004/e5/GeoDiffusion')
from utils.generation_utils import tokenize_coordinates, dataset2classes  # noqa: E402
from diffusers import (AutoencoderKL, DDPMScheduler,  # noqa: E402
                       UNet2DConditionModel)
from transformers import CLIPTextModel, CLIPTokenizer  # noqa: E402

BASE = '/dev/shm/e5/fsda_supp/r3v2/geo_tw_512'
CK = Path('/dev/shm/e5/fsda_supp/r3v2/s3_ckpt21/ep6')
S2_BOX = Path('/dev/shm/e5/fsda_supp/r3v2/s2_diff/per_box.csv')
STATS = Path('/dev/shm/e5/fsda_supp/r3v3/spin_class_stats.json')
FX_IMG = Path('/dev/shm/e5/k7x1fx/images/train')
K7_LBL = Path('/dev/shm/e5/k7/labels/train')
LBL_DAY = Path('/home/njupt004/e5/labels_day')
DET = '/home/njupt004/e5/runs/ft_k7x1fx/weights/best.pt'
OUT = Path('/dev/shm/e5/r3v3_spin_mcls')
CLASS2TEXT = dataset2classes['nuimages']['class2text']
TEMPLATE = ('A {timeofday} {weather} driving scene image of {camera} camera '
            'with {bbox}')
W, H = 768, 432
W0, H0 = 1280, 720
CW, CH = 384, 216
FEATHER_R = 12
SEED = 778
# (cls_id, class2text key, n) — 稀缺序 bus 1641 < truck 4.4k, 各 1k
SPEC = [(3, 'bus', 1000), (4, 'truck', 1000)]


def iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    it = iw * ih
    return it / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - it)


def nbox_to_xy(b):
    cx, cy, w, h = b
    return (cx - w/2, cy - h/2, cx + w/2, cy + h/2)


def gray(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def harmonize(patch01, host01, off=0.0):
    g, hg = gray(patch01), gray(host01)
    s = float(hg.std() / max(g.std(), 1e-6))
    return np.clip((patch01 - g.mean()) * s + hg.mean() + off, 0.0, 1.0)


def feather_mask(pw, ph, r=FEATHER_R):
    m = Image.new('L', (pw, ph), 0)
    ImageDraw.Draw(m).rectangle([r, r, pw - r, ph - r], fill=255)
    return np.asarray(m.filter(ImageFilter.GaussianBlur(r)), np.float32) / 255.0


def load_fx_boxes():
    by = {}
    with open(S2_BOX) as f:
        for row in csv.reader(f):
            if row[0] == 'stem':
                continue
            by.setdefault(row[0], []).append(
                (int(row[1]), *[float(v) for v in row[2:6]]))
    return by


def pos_prior(by, cls):
    """该类小框 (h≤64px) 的 cx/cy p5–p95 截断 + 安全边距 → 采样范围"""
    cx, cy = [], []
    for boxes in by.values():
        for c, x, y, w, h in boxes:
            if c == cls and h * H0 <= 64:
                cx.append(x)
                cy.append(y)
    assert len(cx) >= 30, f'cls{cls} 小框不足: {len(cx)}'
    lo_x = max(.10, float(np.percentile(cx, 5)))
    hi_x = min(.90, float(np.percentile(cx, 95)))
    lo_y = max(.25, float(np.percentile(cy, 5)))
    hi_y = min(.88, float(np.percentile(cy, 95)))
    assert lo_x < hi_x and lo_y < hi_y, (lo_x, hi_x, lo_y, hi_y)
    return lo_x, hi_x, lo_y, hi_y


def selftest():
    assert iou(nbox_to_xy((.5, .5, .2, .2)), (.4, .4, .6, .6)) > 0.99
    host = np.full((50, 60, 3), 0.2, np.float32)
    patch = np.full((20, 30, 3), 0.6, np.float32)
    assert abs(float(gray(harmonize(patch, host, off=-0.04)).mean())
               - 0.16) < 1e-4
    fm = feather_mask(64, 48, r=8)
    assert fm[24, 32] > 0.9 and fm[24, 32] - fm[0, 0] > 0.5
    # 走真实代码路径的几何断言 (v1 教训: 恒真式不算护栏) — 宽 aspect 大车
    for cx, cy, w, h in ((.45, .50, .09, .05), (.15, .30, .12, .06),
                         (.85, .62, .08, .045)):
        x0 = min(max(int(cx * W0 - CW / 2), 0), W0 - CW)
        y0 = min(max(int(cy * H0 - CH / 2), 0), H0 - CH)
        rel = ((cx * W0 - x0) / CW, (cy * H0 - y0) / CH,
               w * W0 / CW, h * H0 / CH)
        assert 0 < rel[0] - rel[2] / 2 and rel[0] + rel[2] / 2 < 1
        assert 0 < rel[1] - rel[3] / 2 and rel[1] + rel[3] / 2 < 1
        assert abs(rel[2] * W / W0 / w - 2.0) < 1e-6
        assert abs(rel[3] * H / H0 / h - 2.0) < 1e-6
        px, py = min(max(int(cx * W0 - W / 2), 0), W0 - W), \
            min(max(int(cy * H0 - H / 2), 0), H0 - H)
        bx = ((px + rel[0] * W) / W0, (py + rel[1] * H) / H0,
              rel[2] * W / W0, rel[3] * H / H0)
        assert all(0 < v < 1 for v in bx)
        hpx = bx[3] * H0
        assert 2 * h * H0 - 1e-6 <= hpx <= 2 * h * H0 + 1e-6
    # 类词表存在性
    for _, key, _n in SPEC:
        assert key in CLASS2TEXT, key
    print('[selftest] OK')


def main():
    (OUT / 'images').mkdir(parents=True, exist_ok=True)
    (OUT / 'labels').mkdir(parents=True, exist_ok=True)
    stats = json.loads(STATS.read_text())
    rng = random.Random(SEED)
    fx_by = load_fx_boxes()

    plans = []
    for cls, key, n in SPEC:
        name = {'bus': 'bus', 'truck': 'truck'}[key]
        zero = [s for s in fx_by if not any(b[0] == cls for b in fx_by[s])]
        rng.shuffle(zero)
        assert len(zero) >= n, f'{name} 零框茎不足: {len(zero)}'
        pool = []
        for p in sorted(LBL_DAY.glob('*.txt')):
            for line in p.read_text().strip().splitlines():
                q = line.split()
                if int(float(q[0])) == cls:
                    _, _, w, h = map(float, q[1:5])
                    if 20 <= h * H0 <= 64:
                        pool.append((w, h))
            if len(pool) >= 2000:
                break
        assert len(pool) >= 500, f'{name} day 池不足: {len(pool)}'
        prior = pos_prior(fx_by, cls)
        dr = stats[name]['dr']
        print(f'[plan] {name}: hosts={len(zero)} pool={len(pool)} '
              f'prior={prior} dr={dr:+.4f}', flush=True)
        plans.append({'cls': cls, 'key': key, 'name': name, 'n': n,
                      'stems': zero[:n], 'pool': pool, 'prior': prior,
                      'dr': dr})

    tok = CLIPTokenizer.from_pretrained(CK / 'tokenizer')
    txt = CLIPTextModel.from_pretrained(CK / 'text_encoder',
                                        torch_dtype=torch.float16)
    vae = AutoencoderKL.from_pretrained(BASE, subfolder='vae',
                                        torch_dtype=torch.float16)
    unet = UNet2DConditionModel.from_pretrained(CK / 'unet',
                                                torch_dtype=torch.float16)
    sch = DDPMScheduler.from_pretrained(BASE, subfolder='scheduler')
    for m in (txt, vae, unet):
        m.to('cuda')
    uncond = tok('', padding='max_length', max_length=77,
                 return_tensors='pt').input_ids.to('cuda')
    uncond_e = txt(uncond)[0].half()
    sch.set_timesteps(50)
    fb = feather_mask(W, H)[..., None]

    from ultralytics import YOLO  # 随行 QC (计量 + 软熔断)
    det = YOLO(DET)

    summary = {}
    gi = 0
    for pl in plans:
        cls, key, name, n = pl['cls'], pl['key'], pl['name'], pl['n']
        (lo_x, hi_x, lo_y, hi_y), pool, dr = pl['prior'], pl['pool'], pl['dr']
        hits = 0
        for i, stem in enumerate(pl['stems']):
            w, h = pool[rng.randrange(len(pool))]
            cx = cy = None
            for _ in range(20):
                cx = rng.uniform(lo_x, hi_x)
                cy = rng.uniform(lo_y, hi_y)
                if all(iou(nbox_to_xy((cx, cy, w, h)), nbox_to_xy(b[1:5])) < .2
                       for b in fx_by[stem]):
                    break
            x0 = min(max(int(cx * W0 - CW / 2), 0), W0 - CW)
            y0 = min(max(int(cy * H0 - CH / 2), 0), H0 - CH)
            rel = ((cx * W0 - x0) / CW, (cy * H0 - y0) / CH,
                   w * W0 / CW, h * H0 / CH)  # 双轴 2× (B2)
            toks = (tokenize_coordinates(rel[0] - rel[2] / 2, rel[1] - rel[3] / 2,
                                         [512, 512]) + ' '
                    + tokenize_coordinates(rel[0] + rel[2] / 2,
                                           rel[1] + rel[3] / 2, [512, 512]))
            prompt = TEMPLATE.format(timeofday='night', weather='sunny',
                                     camera='front',
                                     bbox=' '.join([CLASS2TEXT[key], toks]))
            g = torch.Generator('cuda').manual_seed(95000 + gi)
            gi += 1
            with torch.no_grad():
                lat = torch.randn((1, 4, H // 8, W // 8), generator=g,
                                  device='cuda', dtype=torch.float16)
                pi = tok(prompt, padding='max_length', max_length=77,
                         return_tensors='pt', truncation=True
                         ).input_ids.to('cuda')
                emb = txt(pi)[0].half()
                for t in sch.timesteps:
                    pr = unet(torch.cat([lat] * 2), t,
                              encoder_hidden_states=torch.cat([uncond_e, emb])
                              )['sample']
                    u, c = pr.chunk(2)
                    lat = sch.step(u + 5.0 * (c - u), t, lat,
                                   return_dict=False)[0]
                y = vae.decode(lat / 0.18215).sample[0].float().clamp(-1, 1)
            gen01 = ((y.permute(1, 2, 0).cpu().numpy() * 0.5 + 0.5)
                     ).astype(np.float32)

            fx01 = np.asarray(Image.open(FX_IMG / f'{stem}.png').convert('RGB'),
                              dtype=np.float32) / 255.0
            px = min(max(int(cx * W0 - W / 2), 0), W0 - W)
            py = min(max(int(cy * H0 - H / 2), 0), H0 - H)
            patch = harmonize(gen01, fx01, dr)
            reg = fx01[py:py + H, px:px + W]
            fx01[py:py + H, px:px + W] = patch * fb + reg * (1 - fb)
            bx = ((px + rel[0] * W) / W0, (py + rel[1] * H) / H0,
                  rel[2] * W / W0, rel[3] * H / H0)
            # 逐张几何熔断 (v1 教训: 产物断言, 不等收尾)
            assert 40 <= bx[3] * H0 <= 128, \
                f'{stem} h_px={bx[3]*H0:.1f} 几何漂移'
            img_p = OUT / 'images' / f'{stem}p{cls}.jpg'
            Image.fromarray((fx01 * 255).astype(np.uint8)).save(
                img_p, quality=92)
            lbl = K7_LBL / f'{stem}.txt'
            lines = lbl.read_text().strip().splitlines() if lbl.exists() else []
            lines.append(f'{cls} {bx[0]:.6f} {bx[1]:.6f} '
                         f'{bx[2]:.6f} {bx[3]:.6f}')
            (OUT / 'labels' / f'{stem}p{cls}.txt').write_text(
                '\n'.join(lines) + '\n')

            b = det.predict(str(img_p), imgsz=1280, conf=0.25,
                            verbose=False)[0].boxes
            hit = 0
            if b is not None and len(b):
                for cl, (xa, ya, xb, yb) in zip(
                        b.cls.cpu().numpy().astype(int), b.xyxy.cpu().numpy()):
                    if cl == cls:
                        hit = int(iou(nbox_to_xy(bx), (xa / W0, ya / H0,
                                                      xb / W0, yb / H0)) >= .5)
                        if hit:
                            break
            hits += hit
            if (i + 1) == 20:
                print(f'[mini-probe] {name} first20 verify={hits/20:.3f}',
                      flush=True)
                assert hits >= 2, \
                    f'PROBE_FAIL {name} first20 verify={hits/20:.3f} (<0.10)'
            if (i + 1) % 100 == 0:
                print(f'[gen] {name} {i + 1}/{n} verify={hits/(i+1):.3f}',
                      flush=True)
        summary[name] = {'n': n, 'dr': round(dr, 4),
                         'verify_rate': round(hits / n, 4)}
        print(f'[done] {name}: {summary[name]}', flush=True)

    (OUT / 'gen_summary.json').write_text(json.dumps(summary, indent=1))
    (OUT / 'GEN_DONE').write_text('ok')
    print(json.dumps(summary, indent=1), flush=True)
    print('[spin_mcls_gen] DONE', flush=True)


if __name__ == '__main__':
    if '--selftest' in sys.argv:
        selftest()
    else:
        main()