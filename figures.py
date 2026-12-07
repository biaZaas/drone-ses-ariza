"""README görselleri: sınıf başına ortalama log-mel spektrogram ve eğitim eğrisi."""
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from prepare import CLASSES9  # noqa: E402

ROOT = Path(__file__).parent
RES = ROOT / 'results'
d = np.load(ROOT / 'data' / 'features_test.npz')
mel, y = d['mel'], d['y9']

fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
for ax, (lab, cls) in zip(axes, [('Normal (N)', 0), ('Motor 1 arızası (MF1)', 1), ('Pervane 1 kesik (PC1)', 5)]):
    m = mel[y == cls].mean(0)
    ax.imshow(m, origin='lower', aspect='auto', cmap='magma', extent=[0, 0.5, 0, 64])
    ax.set_title(lab)
    ax.set_xlabel('Zaman (sn)')
axes[0].set_ylabel('Mel bandı (0–8 kHz)')
fig.suptitle('Test setinde sınıf başına ortalama log-mel spektrogram')
fig.tight_layout()
fig.savefig(RES / 'ortalama_spektrogramlar.png', dpi=130)

# Normal ile farkı: hangi frekanslar arızada değişiyor
fig, ax = plt.subplots(figsize=(7, 3.4))
base = mel[y == 0].mean((0, 2))
for cls in [1, 2, 3, 4, 5, 6, 7, 8]:
    ax.plot(mel[y == cls].mean((0, 2)) - base, label=CLASSES9[cls], lw=1.2, ls='-' if cls <= 4 else '--')
ax.axhline(0, color='k', lw=0.6)
ax.set_xlabel('Mel bandı (düşük → yüksek frekans)')
ax.set_ylabel('Normale göre fark (log)')
ax.set_title('Arıza sınıflarının normal sese göre spektral farkı')
ax.legend(ncol=4, fontsize=8)
fig.tight_layout()
fig.savefig(RES / 'spektral_fark.png', dpi=130)

m = json.loads((RES / 'metrics_grup.json').read_text(encoding='utf-8'))
h = m['cnn_gecmis']
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot([e['epoch'] for e in h], [e['kayip'] for e in h], label='eğitim kaybı')
ax2 = ax.twinx()
ax2.plot([e['epoch'] for e in h], [e['val_makro_f1'] for e in h], color='tab:orange', label='val makro F1')
ax.set_xlabel('Epoch')
ax.set_ylabel('Kayıp')
ax2.set_ylabel('Val makro F1')
ax.set_title('CNN eğitim eğrisi (sızıntısız grup bölünmesi)')
fig.legend(loc='center right', bbox_to_anchor=(0.85, 0.5))
fig.tight_layout()
fig.savefig(RES / 'egitim_egrisi.png', dpi=130)
print('Görseller kaydedildi:', RES)
