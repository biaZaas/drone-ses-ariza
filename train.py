"""Drone motor/pervane arıza sınıflandırması.

İki yöntem aynı train/valid/test bölünmesinde karşılaştırılır:
  1) Temel model: el yapımı FFT özellikleri + Random Forest
     (Araç Arıza Tespit uygulamasındaki ses analizinin devamı)
  2) Küçük CNN: log-mel spektrogram üzerinde 2B evrişimli ağ

Sınıflar (9): N, MF1-4 (motor arızası, motor no), PC1-4 (pervane kesiği, pervane no)
Ayrıca 9 sınıflık tahminden türetilen sonuçlar raporlanır:
  - ikili: normal / arızalı
  - 3 sınıf: normal / motor / pervane

Kullanım: python train.py --epochs 20
Çıktı: results/metrics.json, results/*.png, models/cnn.pt
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from prepare import CLASSES3, CLASSES9

ROOT = Path(__file__).parent
RES = ROOT / 'results'
MODELS = ROOT / 'models'


def load(split):
    d = np.load(ROOT / 'data' / f'features_{split}.npz')
    return {k: d[k] for k in d.files}


def source_key(name):
    """Kaynak drone kaydı: (yön, arıza, kayıt no). Aynı kayıt farklı arka plan gürültüleriyle
    birden fazla dosyada geçer; bu anahtar onları gruplar."""
    p = str(name).replace('_mic1', '').replace('_mic2', '').split('_')
    return f'{p[1]}_{p[2]}_{p[3]}'


def group_split(parts, seed=0, ratios=(0.6, 0.2, 0.2)):
    """Resmi bölünmeler birleştirilip kaynak kayda göre yeniden bölünür:
    bir kaynak kaydın tüm gürültülü kopyaları aynı bölünmeye düşer (sızıntı yok)."""
    allp = {k: np.concatenate([p[k] for p in parts]) for k in ('mel', 'hand', 'y9', 'y3', 'yon', 'dosya')}
    keys = np.array([source_key(n) for n in allp['dosya']])
    uniq = np.unique(keys)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n1, n2 = int(len(uniq) * ratios[0]), int(len(uniq) * (ratios[0] + ratios[1]))
    sets = [set(uniq[:n1]), set(uniq[n1:n2]), set(uniq[n2:])]
    out = []
    for s in sets:
        m = np.array([k in s for k in keys])
        out.append({**{k: v[m] for k, v in allp.items()}, 'sr': parts[0]['sr']})
    return out


def _parts(name):
    return str(name).replace('_mic1', '').replace('_mic2', '').split('_')


def assign_split(parts, mode, seed=0):
    """Daha katı bölünmeler (resmi bölünmeler birleştirilip yeniden ayrılır):
    blok: her uçuş koşulunun (yön, arıza) kayıt numarası sırasıyla ilk %60'ı eğitim, sonraki %20'si
          doğrulama, son %20'si test. Kayıtlar sürekli uçuştan kesilmiş ardışık parçalar olduğu için
          komşu parçaların eğitim ve teste dağılmasını önler.
    arkaplan: test = eğitimde hiç duyulmamış ortam gürültüsü (ConstructionSite),
              doğrulama = WestDoor, eğitim = diğer üç ortam."""
    allp = {k: np.concatenate([p[k] for p in parts]) for k in ('mel', 'hand', 'y9', 'y3', 'yon', 'dosya')}
    P = [_parts(n) for n in allp['dosya']]
    split = np.zeros(len(P), dtype=int)
    if mode == 'blok':
        cond = {}
        for i, p in enumerate(P):
            cond.setdefault((p[1], p[2]), []).append((int(p[3]), i))
        for lst in cond.values():
            lst.sort()
            n = len(lst)
            for r, (_, i) in enumerate(lst):
                q = r / n
                split[i] = 0 if q < 0.6 else 1 if q < 0.8 else 2
    elif mode == 'arkaplan':
        for i, p in enumerate(P):
            split[i] = 2 if p[4] == 'ConstructionSite' else 1 if p[4] == 'WestDoor' else 0
    out = []
    for s in range(3):
        m = split == s
        out.append({**{k: v[m] for k, v in allp.items()}, 'sr': parts[0]['sr']})
    return out


def to3(y9):
    y9 = np.asarray(y9)
    return np.where(y9 == 0, 0, np.where(y9 <= 4, 1, 2))


def scores(y_true9, y_pred9):
    yt3, yp3 = to3(y_true9), to3(y_pred9)
    ytb, ypb = (np.asarray(y_true9) > 0).astype(int), (np.asarray(y_pred9) > 0).astype(int)
    return {
        'dogruluk_9sinif': round(float(accuracy_score(y_true9, y_pred9)), 4),
        'makro_f1_9sinif': round(float(f1_score(y_true9, y_pred9, average='macro')), 4),
        'dogruluk_3sinif': round(float(accuracy_score(yt3, yp3)), 4),
        'dogruluk_ikili': round(float(accuracy_score(ytb, ypb)), 4),
        'ariza_yakalama_orani': round(float(((ypb == 1) & (ytb == 1)).sum() / max(1, (ytb == 1).sum())), 4),
        'yanlis_alarm_orani': round(float(((ypb == 1) & (ytb == 0)).sum() / max(1, (ytb == 0).sum())), 4),
    }


class SmallCNN(nn.Module):
    """4 evrişim bloğu (blok başına 2 evrişim) + global ortalama havuzlama: 211.513 parametre."""

    def __init__(self, n_classes=9):
        super().__init__()
        chans = [1, 16, 32, 64, 96]
        blocks = []
        for a, b in zip(chans[:-1], chans[1:]):
            blocks += [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                       nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
        self.features = nn.Sequential(*blocks[:-1])  # son blokta havuzlama yok
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(chans[-1], n_classes))

    def forward(self, x):
        x = self.features(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.head(x)


def spec_augment(x, max_f=8, max_t=6):
    """Eğitimde rastgele frekans/zaman bandı maskeleme."""
    b, _, nf, nt = x.shape
    for i in range(b):
        f = np.random.randint(0, max_f + 1)
        f0 = np.random.randint(0, nf - f + 1)
        x[i, :, f0:f0 + f, :] = 0
        t = np.random.randint(0, min(max_t, nt) + 1)
        t0 = np.random.randint(0, nt - t + 1)
        x[i, :, :, t0:t0 + t] = 0
    return x


def predict(model, X, bs=512):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(model(torch.from_numpy(X[i:i + bs])).argmax(1).numpy())
    return np.concatenate(out)


def plot_cm(y_true, y_pred, labels, path, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)), normalize='true')
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(cm, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha='right')
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f'{cm[i, j]:.2f}', ha='center', va='center', fontsize=8,
                    color='white' if cm[i, j] > 0.5 else 'black')
    ax.set_xlabel('Tahmin')
    ax.set_ylabel('Gerçek')
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fit_cnn(tr, va, save_path, epochs=20, batch=128, lr=2e-3):
    """CNN'i eğitir; doğrulama makro F1'i en iyi olan epoch'u save_path'e kaydeder ve geri yükler.
    Normalizasyon (mu, sd) eğitim setinin log-mel istatistiğidir."""
    mu, sd = tr['mel'].mean(), tr['mel'].std()
    norm = lambda m: ((m - mu) / sd)[:, None].astype(np.float32)  # noqa: E731
    Xtr, Xva = norm(tr['mel']), norm(va['mel'])
    ytr = torch.from_numpy(tr['y9']).long()
    model = SmallCNN()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(Xtr) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    best_f1, history = -1, []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(len(Xtr))
        tot = 0.0
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            xb = torch.from_numpy(spec_augment(Xtr[idx].copy()))
            loss = F.cross_entropy(model(xb), ytr[idx], label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        va_pred = predict(model, Xva)
        va_f1 = f1_score(va['y9'], va_pred, average='macro')
        history.append({'epoch': ep, 'kayip': round(tot / len(Xtr), 4), 'val_makro_f1': round(float(va_f1), 4),
                        'val_dogruluk': round(float(accuracy_score(va['y9'], va_pred)), 4)})
        print(f'epoch {ep:2d}  kayıp {tot / len(Xtr):.4f}  val F1 {va_f1:.4f}  ({time.time() - t0:.0f} sn)', flush=True)
        if va_f1 > best_f1:
            best_f1 = va_f1
            torch.save({'model': model.state_dict(), 'mu': float(mu), 'sd': float(sd), 'sr': int(tr['sr']),
                        'classes': CLASSES9}, save_path)
    train_sec = time.time() - t0
    model.load_state_dict(torch.load(save_path)['model'])
    return model, float(mu), float(sd), history, float(best_f1), train_sec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--split', choices=['resmi', 'grup', 'blok', 'arkaplan'], default='grup',
                    help='resmi: veri setinin kendi train/valid/test klasörleri (kaynak kayıt sızıntısı var); '
                         'grup: kaynak kayda göre yeniden bölünme; blok: uçuş kaydının zaman bloklarına göre; '
                         'arkaplan: test görülmemiş ortam gürültüsüyle')
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    RES.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    tr, va, te = load('train'), load('valid'), load('test')
    if args.split == 'grup':
        tr, va, te = group_split([tr, va, te], seed=args.seed)
    elif args.split in ('blok', 'arkaplan'):
        tr, va, te = assign_split([tr, va, te], args.split, seed=args.seed)
    tag = args.split
    ktr = {source_key(n) for n in tr['dosya']}
    leak = float(np.mean([source_key(n) in ktr for n in te['dosya']]))
    print(f'bölünme: {tag}; test örneklerinin kaynak kaydı eğitimde de olan oranı: {leak:.3f}')
    print(f'train {len(tr["y9"])}, valid {len(va["y9"])}, test {len(te["y9"])} örnek; mel {tr["mel"].shape[1:]}')
    results = {
        'bolunme': tag, 'test_kaynak_cakisma_orani': round(leak, 4),
        'veri': {'train': int(len(tr['y9'])), 'valid': int(len(va['y9'])), 'test': int(len(te['y9'])),
                 'ornekleme_hizi': int(tr['sr']), 'mel_boyutu': list(tr['mel'].shape[1:])},
        'donanim': {'islemci': platform.processor(), 'torch': torch.__version__, 'cihaz': 'cpu',
                    'is_parcacigi': torch.get_num_threads()},
    }

    # ---------- 1) El yapımı FFT özellikleri + Random Forest ----------
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=args.seed)
    rf.fit(tr['hand'], tr['y9'])
    rf_pred = rf.predict(te['hand'])
    results['temel_fft_rf'] = {**scores(te['y9'], rf_pred), 'egitim_sn': round(time.time() - t0, 1)}
    print('FFT+RF test:', results['temel_fft_rf'])
    plot_cm(te['y9'], rf_pred, CLASSES9, RES / f'karisiklik_fft_rf_{tag}.png', 'FFT özellikleri + Random Forest (test)')

    # ---------- 2) Log-mel spektrogram + küçük CNN ----------
    model, mu, sd, history, best_f1, train_sec = fit_cnn(tr, va, MODELS / f'cnn_{tag}.pt',
                                                         args.epochs, args.batch, args.lr)
    n_params = sum(p.numel() for p in model.parameters())
    Xte = ((te['mel'] - mu) / sd)[:, None].astype(np.float32)
    cnn_pred = predict(model, Xte)
    t1 = time.time()
    predict(model, Xte[:1000])
    ms = (time.time() - t1) / min(1000, len(Xte)) * 1000
    results['cnn_logmel'] = {**scores(te['y9'], cnn_pred), 'parametre': n_params, 'epoch': args.epochs,
                             'egitim_sn': round(train_sec, 1), 'cikarim_ms_ornek_cpu': round(ms, 3),
                             'en_iyi_val_makro_f1': round(float(best_f1), 4)}
    results['cnn_gecmis'] = history
    results['cnn_sinif_raporu'] = classification_report(te['y9'], cnn_pred, target_names=CLASSES9, output_dict=True)
    print('CNN test:', results['cnn_logmel'])
    plot_cm(te['y9'], cnn_pred, CLASSES9, RES / f'karisiklik_cnn_{tag}.png', 'Log-mel + CNN (test)')
    plot_cm(to3(te['y9']), to3(cnn_pred), CLASSES3, RES / f'karisiklik_cnn_3sinif_{tag}.png', 'Log-mel + CNN, 3 sınıf (test)')
    (RES / f'metrics_{tag}.json').write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding='utf-8')
    print('Kaydedildi:', (RES / f'metrics_{tag}.json').relative_to(ROOT).as_posix())


if __name__ == '__main__':
    main()
