"""server_k7fxspin_assemble.py — k7fxspin 组臂: k7(7k day) + fx(7k) +
paste2kb(2k bicycle B2) + spin_mcls(bus 1k + truck 1k) = 18k 图多类 SPIN 臂

剂量按稀缺序 (fx 域框数): bicycle 989 → 2k (复用已验证批) / bus 1641 → 1k /
truck 4366 → 1k; person/car 不注 (12.7k/76k 不稀缺)。幂等自断言。
预注册: pooled mAP50 倒退 ≤0.6pp 硬护栏; bicycle/bus/truck 类级 Δ =
方向性观察 (单种子, §五c 类级种子分辨力 ±2~3pp)。
"""
import shutil
from pathlib import Path

K7_IMG = Path('/dev/shm/e5/k7/images/train')
K7_LBL = Path('/dev/shm/e5/k7/labels/train')
FX_IMG = Path('/dev/shm/e5/k7x1fx/images/train')
P2_IMG = Path('/dev/shm/e5/r3v3_paste2kb/images')
P2_LBL = Path('/dev/shm/e5/r3v3_paste2kb/labels')
MC_IMG = Path('/dev/shm/e5/r3v3_spin_mcls/images')
MC_LBL = Path('/dev/shm/e5/r3v3_spin_mcls/labels')
VAL = Path('/home/njupt004/e5/bdd_mixed/images/val')


def main():
    dst = Path('/dev/shm/e5/k7fxspin')
    di = dst / 'images' / 'train'
    dl = dst / 'labels' / 'train'
    di.mkdir(parents=True, exist_ok=True)
    dl.mkdir(parents=True, exist_ok=True)

    days = sorted(K7_IMG.glob('*.jpg'))
    assert len(days) == 7000, f'k7 源异常: {len(days)}'
    for p in days:
        q = di / p.name
        if not q.exists():
            q.hardlink_to(p)
        lb = dl / f'{p.stem}.txt'
        if not lb.exists():
            shutil.copy2(K7_LBL / f'{p.stem}.txt', lb)
        r = FX_IMG / f'{p.stem}.png'
        assert r.exists(), f'fx 渲染缺: {p.stem}'
        q = di / r.name
        if not q.exists():
            q.hardlink_to(r)

    p2 = sorted(P2_IMG.glob('*p.jpg'))
    assert len(p2) == 2000, f'paste2kb 源不足: {len(p2)}'
    for p in p2:
        q = di / p.name
        if not q.exists():
            q.hardlink_to(p)
        lb = dl / f'{p.stem}.txt'
        if not lb.exists():
            shutil.copy2(P2_LBL / f'{p.stem}.txt', lb)

    mc = sorted(MC_IMG.glob('*.jpg'))
    assert len(mc) == 2000, f'spin_mcls 源不足: {len(mc)}'
    n_bus = sum(1 for p in mc if p.stem.endswith('p3'))
    n_truck = sum(1 for p in mc if p.stem.endswith('p4'))
    assert n_bus == 1000 and n_truck == 1000, (n_bus, n_truck)
    for p in mc:
        q = di / p.name
        if not q.exists():
            q.hardlink_to(p)
        lb = dl / f'{p.stem}.txt'
        if not lb.exists():
            shutil.copy2(MC_LBL / f'{p.stem}.txt', lb)

    n_img, n_lbl = len(list(di.iterdir())), len(list(dl.iterdir()))
    assert n_img == 18000 and n_lbl == 11000, (n_img, n_lbl)
    assert len(list(VAL.iterdir())) == 224
    for c in (dst / 'labels').rglob('*.cache'):
        c.unlink()
    yml = Path('/dev/shm/e5/k7fxspin.yaml')
    yml.write_text(f'path: /dev/shm/e5/k7fxspin\ntrain: images/train\n'
                   f'val: {VAL}\nnc: 5\n'
                   f'names: [person, bicycle, car, bus, truck]\n')
    print(f'[k7fxspin] img={n_img} lbl={n_lbl} '
          f'(bus={n_bus} truck={n_truck}) -> {yml}  ASM_DONE', flush=True)


if __name__ == '__main__':
    main()