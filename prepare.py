"""KAIST drone ses veri setini özelliklere çevirir.

Dosya adı: {model}_{yön}_{arıza}_{drone_idx}_{arka_plan}_{arka_plan_idx}_{SNR}.wav
arıza: N (normal), MF1-4 (motor arızası), PC1-4 (pervane kesiği)
Bölünme: veri setinin kendi train/valid/test klasörleri (6:2:2) kullanılır.

Çıktı: data/features_{split}.npz  (mel: N×64×T, hand: N×17, y9, y3, yon, dosya)
       --tag B verilirse data/features_{split}_B.npz (drone A dosyalarının üzerine yazılmaz)
Kullanım: python prepare.py --root data/raw/A --mic mic1 [--limit 0]
          python prepare.py --root data/raw/B --mic mic1 --tag B
"""
import argparse
import re
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from features import handcrafted, log_mel

CLASSES9 = ['N', 'MF1', 'MF2', 'MF3', 'MF4', 'PC1', 'PC2', 'PC3', 'PC4']
CLASSES3 = ['Normal', 'Motor arızası', 'Pervane kesiği']
DIRECTIONS = ['F', 'B', 'R', 'L', 'C', 'CC']
NAME_RE = re.compile(r'^(?P<model>[ABC])_(?P<yon>CC|[FBRLC])_(?P<fault>N|MF[1-4]|PC[1-4])_')


def find_split(path: Path):
    for part in path.parts:
        p = part.lower()
        if p in ('train', 'training'):
            return 'train'
        if p in ('valid', 'val', 'validation'):
            return 'valid'
        if p == 'test':
            return 'test'
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='data/raw')
    ap.add_argument('--mic', default='mic1', help='kullanılacak mikrofon alt klasörü')
    ap.add_argument('--limit', type=int, default=0, help='bölünme başına en fazla dosya (0 = hepsi)')
    ap.add_argument('--out', default='data')
    ap.add_argument('--tag', default='', help='çıktı adı eki (ör. B -> features_train_B.npz)')
    args = ap.parse_args()

    files = [p for p in Path(args.root).rglob('*.wav') if args.mic in [x.lower() for x in p.parts]]
    if not files:
        raise SystemExit(f'{args.root} altında {args.mic} klasöründe .wav bulunamadı')
    by_split = {'train': [], 'valid': [], 'test': []}
    for p in sorted(files):
        s = find_split(p)
        if s and NAME_RE.match(p.name):
            by_split[s].append(p)
    rng = np.random.default_rng(0)
    for split, lst in by_split.items():
        if args.limit and len(lst) > args.limit:
            lst = [lst[i] for i in sorted(rng.choice(len(lst), args.limit, replace=False))]
        t0 = time.time()
        mels, hands, y9, y3, yon, names = [], [], [], [], [], []
        sr0 = None
        skipped = []
        for i, p in enumerate(lst):
            try:
                x, sr = sf.read(p, dtype='float32', always_2d=True)
            except Exception as e:  # bozuk/boş dosya: atla ve raporla
                skipped.append(f'{p.name}: {e}')
                continue
            if len(x) == 0:
                skipped.append(f'{p.name}: boş dosya')
                continue
            x = x.mean(axis=1)
            sr0 = sr0 or sr
            m = NAME_RE.match(p.name)
            fault = m['fault']
            mels.append(log_mel(x, sr))
            hands.append(handcrafted(x, sr))
            y9.append(CLASSES9.index(fault))
            y3.append(0 if fault == 'N' else 1 if fault.startswith('MF') else 2)
            yon.append(DIRECTIONS.index(m['yon']))
            names.append(p.name)
            if (i + 1) % 2000 == 0:
                print(f'  {split}: {i + 1}/{len(lst)}  ({time.time() - t0:.0f} sn)', flush=True)
        T = min(m.shape[1] for m in mels)
        mel = np.stack([m[:, :T] for m in mels])
        np.savez_compressed(
            Path(args.out) / f'features_{split}{"_" + args.tag if args.tag else ""}.npz',
            mel=mel, hand=np.stack(hands), y9=np.array(y9), y3=np.array(y3), yon=np.array(yon),
            dosya=np.array(names), sr=sr0,
        )
        print(f'{split}: {len(mels)} dosya işlendi, {len(skipped)} okunamadı, mel {mel.shape}, sr={sr0}, {time.time() - t0:.0f} sn')
        for s in skipped:
            print('  atlandı:', s)


if __name__ == '__main__':
    main()
