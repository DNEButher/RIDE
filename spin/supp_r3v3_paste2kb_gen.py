"""supp_r3v3_paste2kb_gen.py — 2k B2 贴回图忠实重制 (v1 事故修复版)

v1 事故 (2026-11-16): 进程读到修复前旧字节 — rel[3]=h*H0/CW (÷384) 画出
2×宽 1.125×高 压扁自行车 (标签取证 min/p50/max 22.7/46.6/71.9 = 池×1.125
精确吻合); 且 token 位置直用 (cx,cy) 非探针中心构图 → cy 梯度 0.374→0.060,
verify 0.2145 (探针 B2 .85)。v1 门虽双过 (bicycle +2.29/pooled −0.28) 但
非 B2 配方, 按原令重制。

本版 = plan2_fix B2 逐字: x0/y0 子画布中心构图 (rel≈0.5, token 永在画布
中央) + rel_w=w*W0/CW, rel_h=h*H0/CH (双轴 2×)。selftest 逐轴放大 + token
界内; 生成后回读全部标签硬断言 h_px∈[40,128] (几何漂移熔断, 训练前拦截)。
预注册门不变: bicycle AP50 ≥ +0.5pp vs k7x1fx 同管线 且 pooled 倒退 ≤0.6pp;
QC verify_rate 仅计量。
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
FX_IMG = Path('/dev/shm/e5/k7x1fx/images/train')
K7_LBL = Path('/dev/shm/e5/k7/labels/train')
LBL_DAY = Path('/home/njupt004/e5/labels_day')
DET = '/home/njupt004/e5/runs/ft_k7x1fx/weights/best.pt'
OUT = Path('/dev/shm/e5/r3v3_paste2kb')
CLASS2TEXT = dataset2classes['nuimages']['class2text']
TEMPLATE = ('A {timeofday} {weather} driving scene image of {camera} camera '
            'with {bbox}')
W, H = 768, 432
W0, H0 = 1280, 720
CW, CH = 384, 216
N = 2000
FEATHER_R = 12
SEED = 777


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


def load_fx_boxes():
    by = {}
    with open(S2_BOX) as f:
        for row in csv.reader(f):
            if row[0] == 'stem':
                continue
            by.setdefault(row[0], []).append(
                (int(row[1]), *[float(v) for v in row[2:6]]))
    return by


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


def crop_region(arr, cx, cy, w, h):
    hh, ww = arr.shape[:2]
    bw, bh = max(int(w * ww), 8), max(int(h * hh), 8)
    x0 = max(min(int((cx - w / 2) * ww), max(ww - bw, 0)), 0)
    y0 = max(min(int((cy - h / 2) * hh), max(hh - bh, 0)), 0)
    return arr[y0:y0 + bh, x0:x0 + bw]


def selftest():
    assert iou(nbox_to_xy((.5, .5, .2, .2)), (.4, .4, .6, .6)) > 0.99
    host = np.full((50, 60, 3), 0.2, np.float32)
    patch = np.full((20, 30, 3), 0.6, np.float32)
    assert abs(float(gray(harmonize(patch, host, off=-0.04)).mean())
               - 0.16) < 1e-4
    fm = feather_mask(64, 48, r=8)
    assert fm[24, 32] > 0.9 and fm[24, 32] - fm[0, 0] > 0.5
    # 双轴 2× 放大 + token 界内 (含 clamp 极端位), v1 事故双修复的回归测试
    for cx, cy in ((.5, .7), (.15, .88), (.85, .5), (.3, .55)):
        x0 = min(max(int(cx * W0 - CW / 2), 0), W0 - CW)
        y0 = min(max(int(cy * H0 - CH / 2), 0), H0 - CH)
        rel = ((cx * W0 - x0) / CW, (cy * H0 - y0) / CH,
               .03 * W0 / CW, .06 * H0 / CH)
        assert 0 < rel[0] - rel[2] / 2 and rel[0] + rel[2] / 2 < 1
        assert 0 < rel[1] - rel[3] / 2 and rel[1] + rel[3] / 2 < 1
        assert abs(rel[2] * W / W0 / .03 - 2.0) < 1e-6
        assert abs(rel[3] * H / H0 / .06 - 2.0) < 1e-6
    # 标签几何: B2 注入框归一化回 1280×720
    px, py, rel = 100, 50, (.5, .4, .2, .3)
    bx = ((px + rel[0] * W) / W0, (py + rel[1] * H) / H0,
          rel[2] * W / W0, rel[3] * H / H0)
    assert all(0 < v < 1 for v in bx)
    x1, y1 = nbox_to_xy(bx)[2] * W0, nbox_to_xy(bx)[3] * H0
    assert x1 <= W0 and y1 <= H0
    print('[selftest] OK')


def main():
    (OUT / 'images').mkdir(parents=True, exist_ok=True)
    (OUT / 'labels').mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    fx_by = load_fx_boxes()
    zero = sorted(s for s in fx_by if not any(b[0] == 1 for b in fx_by[s]))
    stems = rng.sample(zero, min(N, len(zero)))
    assert len(stems) == N, f'0-bicycle 茎不足: {len(zero)}'

    # δr: fx 真小框周围区域相对亮度中位 (纯域统计, 同 plan2_fix v2)
    ref_region = []
    for s in zero[:100]:
        im = Image.open(FX_IMG / f'{s}.png').convert('RGB').resize(
            (W, H), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        gimg = float(gray(arr).mean())
        for cls, cx, cy, w, h in fx_by[s]:
            if h * H0 <= 64:
                reg = crop_region(arr, cx, cy, 128 / W, 72 / H)
                ref_region.append(float(gray(reg).mean()) - gimg)
    dr = float(np.median(ref_region))
    print(f'[ref] region_med(dr)={dr:+.4f} n={len(ref_region)}', flush=True)

    pool = []
    for p in sorted(LBL_DAY.glob('*.txt')):
        for line in p.read_text().strip().splitlines():
            q = line.split()
            if int(float(q[0])) == 1:
                _, _, w, h = map(float, q[1:5])
                if 20 <= h * H0 <= 64:
                    pool.append((float(q[1]), float(q[2]), w, h))
        if len(pool) >= 2000:
            break
    print(f'[pool] {len(pool)} day bicycle boxes', flush=True)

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

    for i, stem in enumerate(stems):
        _, _, w, h = pool[rng.randrange(len(pool))]
        cx = cy = None
        for _ in range(20):
            cx, cy = rng.uniform(.15, .85), rng.uniform(.50, .88)
            if all(iou(nbox_to_xy((cx, cy, w, h)), nbox_to_xy(b[1:5])) < .2
                   for b in fx_by[stem]):
                break
        # 探针逐字: 子画布 384×216 中心构图, token 永在生成画布中央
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
                                 bbox=' '.join([CLASS2TEXT['bicycle'], toks]))
        g = torch.Generator('cuda').manual_seed(90000 + i)
        with torch.no_grad():
            lat = torch.randn((1, 4, H // 8, W // 8), generator=g,
                              device='cuda', dtype=torch.float16)
            pi = tok(prompt, padding='max_length', max_length=77,
                     return_tensors='pt', truncation=True).input_ids.to('cuda')
            emb = txt(pi)[0].half()
            for t in sch.timesteps:
                pr = unet(torch.cat([lat] * 2), t,
                          encoder_hidden_states=torch.cat([uncond_e, emb])
                          )['sample']
                u, c = pr.chunk(2)
                lat = sch.step(u + 5.0 * (c - u), t, lat,
                               return_dict=False)[0]
            y = vae.decode(lat / 0.18215).sample[0].float().clamp(-1, 1)
        gen01 = ((y.permute(1, 2, 0).cpu().numpy() * 0.5 + 0.5)).astype(
            np.float32)

        fx01 = np.asarray(Image.open(FX_IMG / f'{stem}.png').convert('RGB'),
                          dtype=np.float32) / 255.0
        px = min(max(int(cx * W0 - W / 2), 0), W0 - W)
        py = min(max(int(cy * H0 - H / 2), 0), H0 - H)
        patch = harmonize(gen01, fx01, dr)
        reg = fx01[py:py + H, px:px + W]
        fx01[py:py + H, px:px + W] = patch * fb + reg * (1 - fb)
        bx = ((px + rel[0] * W) / W0, (py + rel[1] * H) / H0,
              rel[2] * W / W0, rel[3] * H / H0)
        Image.fromarray((fx01 * 255).astype(np.uint8)).save(
            OUT / 'images' / f'{stem}p.jpg', quality=92)
        lbl = K7_LBL / f'{stem}.txt'
        lines = lbl.read_text().strip().splitlines() if lbl.exists() else []
        lines.append(f'1 {bx[0]:.6f} {bx[1]:.6f} {bx[2]:.6f} {bx[3]:.6f}')
        (OUT / 'labels' / f'{stem}p.txt').write_text('\n'.join(lines) + '\n')
        if (i + 1) % 100 == 0:
            print(f'[gen] {i + 1}/{N}', flush=True)

    # 硬护栏: 回读全部注入标签, h_px 必须 ∈ [40,128] (2× 的 20-64px)
    # v1 事故 (÷384 → h_px 22.7-71.9) 在此熔断, 训练前拦截
    n_lbl = 0
    for lf in sorted((OUT / 'labels').glob('*.txt')):
        hpx = float(lf.read_text().splitlines()[-1].split()[4]) * H0
        assert 40 <= hpx <= 128, f'{lf.name} h_px={hpx:.1f} 几何漂移'
        n_lbl += 1
    assert n_lbl == N, f'标签数 {n_lbl} != {N}'
    print(f'[guard] {n_lbl} labels h_px∈[40,128] OK', flush=True)

    # QC 计量 (不过滤): ft_fx 对贴回图的注入 bicycle 检出
    from ultralytics import YOLO
    det = YOLO(DET)
    hits = 0
    qf = OUT / 'qc.csv'
    with open(qf, 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['stem', 'hit'])
        for j, stem in enumerate(stems):
            p = OUT / 'images' / f'{stem}p.jpg'
            b = det.predict(str(p), imgsz=1280, conf=0.25, verbose=False
                            )[0].boxes
            preds = []
            if b is not None and len(b):
                for cl, (x0_, y0_, x1_, y1_) in zip(
                        b.cls.cpu().numpy().astype(int), b.xyxy.cpu().numpy()):
                    if cl == 1:
                        preds.append((x0_ / W0, y0_ / H0, x1_ / W0, y1_ / H0))
            lf = (OUT / 'labels' / f'{stem}p.txt').read_text().splitlines()
            last = lf[-1].split()
            bx = tuple(float(v) for v in last[1:5])
            hit = int(any(iou(nbox_to_xy(bx), q) >= .5 for q in preds))
            hits += hit
            wr.writerow([stem, hit])
            if (j + 1) % 500 == 0:
                print(f'[qc] {j + 1}/{N} rate={hits / (j + 1):.3f}',
                      flush=True)
    sm = {'n': N, 'dr': round(dr, 4), 'verify_rate': round(hits / N, 4)}
    (OUT / 'gen_summary.json').write_text(json.dumps(sm, indent=1))
    (OUT / 'GEN_DONE').write_text('ok')
    print(json.dumps(sm, indent=1), flush=True)
    print('[paste2kb_gen] DONE', flush=True)


if __name__ == '__main__':
    if '--selftest' in sys.argv:
        selftest()
    else:
        main()