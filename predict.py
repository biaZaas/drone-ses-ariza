"""Bir ses kaydını eğitilmiş CNN ile sınıflandırır.

Kullanım: python predict.py kayit.wav [--model models/cnn_grup.pt]
Kayıt 0,5 sn'den uzunsa 0,5 sn'lik pencerelere bölünür, olasılıkların ortalaması alınır.
"""
import argparse

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from features import log_mel
from train import SmallCNN

NAMES = {
    'N': 'Normal', 'MF1': 'Motor 1 arızası', 'MF2': 'Motor 2 arızası', 'MF3': 'Motor 3 arızası',
    'MF4': 'Motor 4 arızası', 'PC1': 'Pervane 1 kesik', 'PC2': 'Pervane 2 kesik', 'PC3': 'Pervane 3 kesik',
    'PC4': 'Pervane 4 kesik',
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('wav')
    ap.add_argument('--model', default='models/cnn_grup.pt')
    args = ap.parse_args()
    ck = torch.load(args.model)
    model = SmallCNN(len(ck['classes']))
    model.load_state_dict(ck['model'])
    model.eval()
    x, sr = sf.read(args.wav, dtype='float32', always_2d=True)
    x = x.mean(1)
    if sr != ck['sr']:
        x = resample_poly(x, ck['sr'], sr).astype(np.float32)
    win = ck['sr'] // 2
    starts = range(0, max(1, len(x) - win + 1), win)
    mels = [log_mel(np.pad(x[s:s + win], (0, max(0, win - len(x[s:s + win])))), ck['sr'])[:, :28] for s in starts]
    X = ((np.stack(mels) - ck['mu']) / ck['sd'])[:, None].astype(np.float32)
    with torch.no_grad():
        p = torch.softmax(model(torch.from_numpy(X)), 1).mean(0).numpy()
    order = np.argsort(-p)
    print(f'{len(mels)} pencere incelendi. Sonuç:')
    for i in order[:3]:
        print(f'  {NAMES[ck["classes"][i]]:<18} %{p[i] * 100:.1f}')


if __name__ == '__main__':
    main()
