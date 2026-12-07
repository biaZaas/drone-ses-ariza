"""Farklı drone'a genelleme deneyleri.

Deneyler (veri: her drone'un mikrofon 1 kayıtları; önce prepare.py --tag B / --tag C çalıştırılmalı):
  a_to_bc : drone A'da 'blok' bölünmesiyle eğitilmiş modeller (CNN: models/cnn_blok.pt, RF: aynı
            ayarlarla yeniden eğitilir) drone B ve C'nin TÜM kayıtlarında test edilir.
  ab_to_c : A ve B'nin 'blok' eğitim kısımlarıyla yeni CNN ve RF eğitilir; C'nin tüm kayıtlarında,
            ayrıca A ve B'nin blok test kısımlarında test edilir.
  analiz  : alan kaymasının kaynağı: drone başına ortalama spektrum, baskın frekans ve
            "kaydın hangi drone'dan geldiği" sınıflandırıcısı.

CNN iki şekilde değerlendirilir:
  egitim_norm : log-mel, eğitim setinin ortalama/std'siyle normalize edilir (train.py ile aynı)
  hedef_norm  : log-mel, hedef drone'un kendi ortalama/std'siyle normalize edilir (etiket kullanılmaz;
                basit, denetimsiz bir alan uyarlaması)

Kullanım: python cross_drone.py --exp a_to_bc --name a_to_bc
Çıktı:    results/capraz_drone/<name>/metrics.json (+ karışıklık matrisleri). Var olan ad reddedilir.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import cross_val_score

from prepare import CLASSES9
from train import SmallCNN, assign_split, fit_cnn, plot_cm, predict, scores

ROOT = Path(__file__).parent
KEYS = ('mel', 'hand', 'y9', 'y3', 'yon', 'dosya')


def load_drone(tag):
    """Bir drone'un üç resmi bölünmesini döndürür (A için ek yok, B/C için _B/_C)."""
    sfx = '' if tag == 'A' else f'_{tag}'
    out = []
    for s in ('train', 'valid', 'test'):
        d = np.load(ROOT / 'data' / f'features_{s}{sfx}.npz')
        out.append({k: d[k] for k in d.files})
    return out


def concat(parts):
    T = min(p['mel'].shape[2] for p in parts)
    out = {k: np.concatenate([p[k][:, :, :T] if k == 'mel' else p[k] for p in parts]) for k in KEYS}
    out['sr'] = parts[0]['sr']
    return out


def blok(tag):
    return assign_split(load_drone(tag), 'blok')


def cnn_eval(model, data, mu, sd):
    X = ((data['mel'] - mu) / sd)[:, None].astype(np.float32)
    return predict(model, X)


def evaluate(name, y, pred):
    rep = classification_report(y, pred, labels=range(9), target_names=CLASSES9, output_dict=True, zero_division=0)
    dist = np.bincount(pred, minlength=9) / len(pred)
    return {**scores(y, pred), 'n': int(len(y)),
            'sinif_f1': {c: round(rep[c]['f1-score'], 4) for c in CLASSES9},
            'tahmin_dagilimi': {c: round(float(v), 4) for c, v in zip(CLASSES9, dist)}}


def run_eval(out, tag, rf, model, mu, sd, targets):
    """targets: {ad: veri}. Her hedef için RF ve CNN (iki normalizasyon) sonuçlarını yazar."""
    res = {}
    for tname, d in targets.items():
        r = {'fft_rf': evaluate(tname, d['y9'], rf.predict(d['hand']))}
        p = cnn_eval(model, d, mu, sd)
        r['cnn_egitim_norm'] = evaluate(tname, d['y9'], p)
        p2 = cnn_eval(model, d, float(d['mel'].mean()), float(d['mel'].std()))
        r['cnn_hedef_norm'] = evaluate(tname, d['y9'], p2)
        plot_cm(d['y9'], p, CLASSES9, out / f'karisiklik_cnn_{tname}.png', f'CNN ({tag}) -> {tname}')
        plot_cm(d['y9'], p2, CLASSES9, out / f'karisiklik_cnn_hedefnorm_{tname}.png',
                f'CNN ({tag}) -> {tname}, hedef normalizasyonu')
        print(f'{tname}: RF {r["fft_rf"]["dogruluk_9sinif"]:.3f} | CNN {r["cnn_egitim_norm"]["dogruluk_9sinif"]:.3f}'
              f' | CNN hedef-norm {r["cnn_hedef_norm"]["dogruluk_9sinif"]:.3f}', flush=True)
        res[tname] = r
    return res


def exp_a_to_bc(out, args):
    trA, vaA, teA = blok('A')
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0).fit(trA['hand'], trA['y9'])
    print(f'RF eğitildi ({time.time() - t0:.0f} sn)')
    ck = torch.load(ROOT / 'models' / 'cnn_blok.pt')
    model = SmallCNN()
    model.load_state_dict(ck['model'])
    targets = {'A_blok_test': teA, 'B_tum': concat(load_drone('B')), 'C_tum': concat(load_drone('C'))}
    return {'egitim': 'A (blok bölünmesi eğitim kısmı)', 'cnn_model': 'models/cnn_blok.pt',
            'egitim_ornek': int(len(trA['y9'])),
            'sonuclar': run_eval(out, 'A', rf, model, ck['mu'], ck['sd'], targets)}


def exp_ab_to_c(out, args):
    trA, vaA, teA = blok('A')
    trB, vaB, teB = blok('B')
    tr, va = concat([trA, trB]), concat([vaA, vaB])
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=args.seed).fit(tr['hand'], tr['y9'])
    print(f'RF eğitildi ({time.time() - t0:.0f} sn); train {len(tr["y9"])}, valid {len(va["y9"])}')
    path = ROOT / 'models' / f'cnn_AB_blok_{args.name}.pt'
    model, mu, sd, hist, best, sec = fit_cnn(tr, va, path, args.epochs, 128, 2e-3)
    targets = {'A_blok_test': teA, 'B_blok_test': teB, 'C_tum': concat(load_drone('C'))}
    return {'egitim': 'A + B (blok bölünmesi eğitim kısımları)', 'cnn_model': path.relative_to(ROOT).as_posix(),
            'egitim_ornek': int(len(tr['y9'])), 'epoch': args.epochs, 'egitim_sn': round(sec, 1),
            'en_iyi_val_makro_f1': round(best, 4), 'cnn_gecmis': hist,
            'sonuclar': run_eval(out, 'A+B', rf, model, mu, sd, targets)}


def exp_analiz(out, args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data = {t: concat(load_drone(t)) for t in 'ABC'}
    res = {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for t, d in data.items():
        n = d['y9'] == 0
        prof = d['mel'][n].mean(axis=(0, 2))
        axes[0].plot(prof, label=f'drone {t}')
        res[t] = {'n': int(len(d['y9'])), 'normal_n': int(n.sum()),
                  'logmel_ort': round(float(d['mel'].mean()), 3), 'logmel_std': round(float(d['mel'].std()), 3)}
    axes[0].set_xlabel('mel bandı (düşük → yüksek frekans)')
    axes[0].set_ylabel('ortalama log-mel (normal sınıf)')
    axes[0].set_title('Normal uçuşun ortalama spektrumu')
    axes[0].legend()
    # Aynı drone içinde arıza farkı vs. droneler arası fark (normal sınıfa göre, log-mel uzaklığı)
    prof = {t: {c: data[t]['mel'][data[t]['y9'] == c].mean(axis=(0, 2)) for c in range(9)} for t in 'ABC'}
    within = {t: float(np.mean([np.linalg.norm(prof[t][c] - prof[t][0]) for c in range(1, 9)])) for t in 'ABC'}
    between = {f'{a}-{b}': float(np.linalg.norm(prof[a][0] - prof[b][0])) for a, b in (('A', 'B'), ('A', 'C'), ('B', 'C'))}
    res['ariza_farki_drone_ici'] = {k: round(v, 3) for k, v in within.items()}
    res['normal_farki_droneler_arasi'] = {k: round(v, 3) for k, v in between.items()}
    labels = list(within) + list(between)
    vals = list(within.values()) + list(between.values())
    axes[1].bar(labels, vals, color=['tab:blue'] * 3 + ['tab:red'] * 3)
    axes[1].set_title('Spektrum uzaklığı: arıza-normal (mavi, drone içi)\nnormal-normal (kırmızı, droneler arası)')
    axes[1].set_ylabel('log-mel profil uzaklığı (L2)')
    fig.tight_layout()
    fig.savefig(out / 'drone_spektrum_farki.png', dpi=130)
    plt.close(fig)
    # Kaydın hangi drone'dan geldiğini el yapımı özelliklerden tahmin etme (5 katlı çapraz doğrulama, alt örnek)
    rng = np.random.default_rng(0)
    X, y = [], []
    for i, t in enumerate('ABC'):
        idx = rng.choice(len(data[t]['y9']), 6000, replace=False)
        X.append(data[t]['hand'][idx])
        y.append(np.full(6000, i))
    acc = cross_val_score(RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0),
                          np.concatenate(X), np.concatenate(y), cv=5)
    res['drone_kimligi_rf_dogruluk'] = round(float(acc.mean()), 4)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', choices=['a_to_bc', 'ab_to_c', 'analiz'], required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    out = ROOT / 'results' / 'capraz_drone' / args.name
    if out.exists():
        raise SystemExit(f'{out.relative_to(ROOT).as_posix()} zaten var; yeni bir --name verin')
    out.mkdir(parents=True)
    t0 = time.time()
    res = {'deney': args.exp, **globals()[f'exp_{args.exp}'](out, args),
           'sure_sn': round(time.time() - t0, 1),
           'donanim': {'islemci': platform.processor(), 'torch': torch.__version__, 'cihaz': 'cpu'}}
    (out / 'metrics.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    print('Kaydedildi:', (out / 'metrics.json').relative_to(ROOT).as_posix())


if __name__ == '__main__':
    main()
