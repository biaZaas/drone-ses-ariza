# Drone Motor ve Pervane Arızası Tespiti — Ses ile (Spektrogram + CNN)

Bir quadcopter'ın çalışma sesinden **motor arızasını ve kesik pervaneyi** tespit eden ve hangi motor/pervanede olduğunu bulan bir sinyal işleme + derin öğrenme projesi.

Bu proje, Araç Arıza Tespit web uygulamamdaki (ayrı, yayımlanmamış proje) FFT tabanlı ses analizinin drone'a taşınmış ve öğrenen bir modele dönüştürülmüş halidir. Uygulamadaki el yapımı FFT özellikleri (spektral merkez, düzlük, bant enerjileri, baskın frekans, darbe yoğunluğu) burada **temel model** olarak kullanıldı ve log-mel spektrogram üzerinde eğitilen küçük bir **CNN** ile karşılaştırıldı.

**Anahtar kavramlar:** sinyal işleme, FFT, STFT, mel spektrogram, evrişimli sinir ağı (CNN), derin öğrenme, PyTorch, veri sızıntısı analizi, alan kayması (domain shift), farklı drone'a genelleme.

## Sonuç özeti (ölçülen)

En katı testte (**zaman bloğu bölünmesi**, aşağıda açıklanıyor) test seti 10.780 kayıt:

| Yöntem | 9 sınıf doğruluk | Makro F1 | 3 sınıf doğruluk (normal/motor/pervane) | Normal/arızalı doğruluk | Arıza yakalama | Yanlış alarm |
|---|---|---|---|---|---|---|
| FFT özellikleri + Random Forest | %50,5 | 0,503 | %68,3 | %86,3 | %90,0 | %44,0 |
| **Log-mel + CNN** | **%89,5** | **0,896** | **%95,8** | **%96,4** | **%97,8** | **%15,4** |

- CNN, el yapımı FFT özelliklerine göre 9 sınıfta **39 puan** daha iyi. FFT özellikleri "bir sorun var" demeyi kısmen başarıyor, ancak arızanın **hangi motor/pervanede** olduğunu ayıramıyor.
- **Pervane kesikleri** neredeyse kusursuz ayrılıyor (F1 0,95–1,00). Pervane kesiği belirgin bir dengesizlik ve harmonik deseni üretiyor.
- En zor sınıflar **motor 3 ve motor 4** (F1 0,75 ve 0,79). Model bu ikisini birbirine karıştırıyor; motor 3 kayıtlarının %19'u motor 4 olarak tahmin edildi.
- Yanlış alarm oranı (%15,4) gerçek kullanım için yüksek. Aşağıdaki "Sınırlamalar" bölümüne bakın.
- **Model drone'a özgü:** aynı CNN görmediği bir drone'da 9 sınıfta %26'ya düşüyor; iki drone ile eğitince üçüncüde %34. Ayrıntılar "Farklı drone'a genelleme" bölümünde.

## Veri seti

**KAIST "Sound-based drone fault classification" veri seti**: [Zenodo 7779574](https://zenodo.org/records/7779574), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Makale: Yi ve ark., *Sound-based drone fault classification using multitask learning*, ICSV29, [arXiv:2304.11708](https://arxiv.org/abs/2304.11708).

- Yankısız odada 3 farklı drone'a takılı mikrofonlarla kaydedilmiş, kampüsün 5 farklı noktasından alınan gürültüyle 10–15 dB SNR'da karıştırılmış.
- 9 sınıf: `N` (normal), `MF1–MF4` (1–4 numaralı motor arızası), `PC1–PC4` (1–4 numaralı pervane kesiği).
- 6 uçuş yönü: ileri, geri, sağ, sol, saat yönü ve tersi.
- Bu projede **drone A** ve **mikrofon 1** kullanıldı: 54.000 kayıt, her biri 0,5 sn, 16 kHz.
- **51 dosya (%0,2) okunamadı** (FLAC çözücü hatası). İndirilen arşivin MD5'i Zenodo'daki değerle aynı (`14a6fd11…`), yani bozukluk kaynağın kendisinde. Bu dosyalar atlandı; listesi `prepare.py` çıktısında yazdırılıyor.

## Yöntem

**Ön işleme** (`features.py`, NumPy ile sıfırdan):
- STFT: 1024 örneklik Hann penceresi, 256 örnek kaydırma.
- 64 bantlı mel filtre bankası (20 Hz – 8 kHz) → log-mel spektrogram, 64 × 28.
- El yapımı 17 FFT özelliği: spektral merkez (ortalama/std), spektral düzlük, baskın frekans, tonalite, %85 rolloff, 6 frekans bandının enerji payı, darbe yoğunluğu, periyodiklik, enerji değişkenliği, log enerji.

**Temel model:** 17 FFT özelliği + Random Forest (300 ağaç).

**CNN** (`train.py`, PyTorch, 211.513 parametre):
- 4 evrişim bloğu (her blokta 2 × [3×3 evrişim + BatchNorm + ReLU], bloklar arası 2×2 max-pool; kanal sayıları 16 → 32 → 64 → 96).
- Global ortalama havuzlama, dropout 0,3, 9 sınıflı çıkış.
- AdamW (lr 2e-3, OneCycle), 20 epoch, batch 128, etiket yumuşatma 0,05.
- Veri artırma: SpecAugment (rastgele frekans ve zaman bandı maskeleme).
- En iyi model doğrulama setindeki makro F1'e göre seçildi; test seti yalnızca en sonda bir kez kullanıldı.
- Eğitim CPU'da yapıldı (AMD Ryzen 7 7840HS): yaklaşık 12–17 dk. Çıkarım örnek başına 0,3–0,8 ms.

![Sınıf başına ortalama spektrogram](results/ortalama_spektrogramlar.png)

![Arıza sınıflarının normale göre spektral farkı](results/spektral_fark.png)

## Değerlendirme: veri sızıntısı ve dört farklı bölünme

Veri setinin kendi train/valid/test bölünmesiyle CNN **%95,1** doğruluk aldı. Bu sonucu raporlamadan önce test setinin eğitim setinden gerçekten bağımsız olup olmadığını kontrol ettim ve iki sorun buldum:

1. **Aynı kayıt, farklı gürültüyle iki tarafta.** Dosya adındaki (yön, arıza, kayıt no) aynı olan eğitim ve test kayıtlarının dalga biçimleri arasındaki normalize çapraz korelasyonun medyanı **0,95**. Rastgele çiftlerde bu değer 0,11. Yani aynı drone kaydı, sadece arka plan gürültüsü değiştirilerek hem eğitimde hem testte yer alıyor. Test örneklerinin %61'i böyle.
2. **Kayıtlar sürekli bir uçuştan kesilmiş ardışık parçalar.** Kayıt numarası komşu olan parçaların korelasyon medyanı **0,53**, aynı koşulda rastgele seçilen parçalarda ise 0,16. Rastgele bölünmede bir parça testteyken komşusu eğitimde olabiliyor.

Bu yüzden aynı model dört bölünmede ayrı ayrı eğitilip test edildi:

| Bölünme | Ne test ediyor | CNN 9 sınıf | CNN makro F1 | CNN normal/arızalı | CNN yanlış alarm | FFT+RF 9 sınıf |
|---|---|---|---|---|---|---|
| `resmi`: veri setinin kendi bölünmesi | — (kayıt sızıntısı var) | %95,1 | 0,951 | %98,4 | %5,8 | %64,5 |
| `grup`: aynı kaydın tüm gürültülü kopyaları aynı tarafta | 1. sızıntı giderildi | %95,3 | 0,953 | %98,4 | %6,3 | %64,9 |
| **`blok`**: her uçuşun ilk %60'ı eğitim, son %20'si test | **1. ve 2. sızıntı giderildi** | **%89,5** | **0,896** | **%96,4** | **%15,4** | **%50,5** |
| `arkaplan`: test, eğitimde hiç duyulmamış ortam gürültüsüyle (inşaat alanı) | Yeni gürültü ortamına genelleme | %93,6 | 0,935 | %98,1 | %11,1 | %59,0 |

Çıkarımlar:
- Gürültülü kopyaların paylaşılması (1. sorun) skoru şişirmemiş: `grup` ile `resmi` neredeyse aynı.
- Asıl şişirme komşu parçalardan geliyor (2. sorun): zaman bloğu bölünmesinde doğruluk **5,6 puan düşüyor** ve yanlış alarm oranı 2,5 katına çıkıyor. Bu, **gerçekçi beklenti** olarak raporlanması gereken değer.
- Görülmemiş gürültü ortamında model büyük ölçüde dayanıklı (%93,6). Not: bu bölünmede aynı drone kayıtlarının başka gürültülerle karışmış kopyaları eğitimde var (test örneklerinin %31'i). Yani bu test yalnızca **gürültü ortamına** genellemeyi ölçüyor, yeni drone sesine genellemeyi değil.

Karışıklık matrisleri `results/karisiklik_*_{bölünme}.png`, tüm sayılar `results/metrics_{bölünme}.json`, eğitim çıktıları `results/egitim_log_{bölünme}.txt` dosyalarında.

![CNN karışıklık matrisi, blok bölünmesi](results/karisiklik_cnn_blok.png)

## Farklı drone'a genelleme

Yukarıdaki tüm sonuçlar **tek bir drone'da** (A) ölçüldü. Veri setinde aynı protokolle kaydedilmiş iki drone daha var (B ve C, mikrofon 1, her biri 54.000 kayıt; B'de 21 dosya okunamadı). İki deney yapıldı (`cross_drone.py`):

1. **A → B, C:** A'da `blok` bölünmesiyle eğitilmiş modeller, B ve C'nin **tüm** kayıtlarında test edildi.
2. **A+B → C:** A ve B'nin `blok` eğitim kısımlarıyla (64.771 kayıt) yeni CNN ve RF eğitildi, C'nin tüm kayıtlarında test edildi.

CNN ayrıca "hedef normalizasyonu" ile de değerlendirildi: log-mel, eğitim setinin değil test drone'unun kendi ortalama/std'siyle normalize edildi (etiket kullanılmayan basit bir alan uyarlaması).

| Eğitim | Test | Yöntem | 9 sınıf | Makro F1 | 3 sınıf | Arıza yakalama | Yanlış alarm |
|---|---|---|---|---|---|---|---|
| A | A (blok test) | FFT + RF | %50,5 | 0,503 | %68,3 | %90,0 | %44,0 |
| A | A (blok test) | CNN | %89,5 | 0,896 | %95,8 | %97,8 | %15,4 |
| A | **B (tümü)** | FFT + RF | %19,7 | 0,172 | %45,8 | %83,6 | %60,7 |
| A | **B (tümü)** | CNN | %25,7 | 0,176 | %58,5 | %68,0 | %26,6 |
| A | **B (tümü)** | CNN, hedef normalizasyonu | %28,8 | 0,211 | %57,8 | %65,0 | %15,9 |
| A | **C (tümü)** | FFT + RF | %15,1 | 0,094 | %40,5 | %75,3 | %59,9 |
| A | **C (tümü)** | CNN | %26,5 | 0,224 | %57,5 | %84,8 | %67,7 |
| A | **C (tümü)** | CNN, hedef normalizasyonu | %22,1 | 0,161 | %52,9 | %74,4 | %48,9 |
| A+B | A (blok test) | CNN | %88,1 | 0,883 | %95,7 | %97,8 | %15,5 |
| A+B | B (blok test) | CNN | %84,3 | 0,844 | %92,6 | %97,1 | %36,0 |
| A+B | **C (tümü)** | FFT + RF | %14,7 | 0,104 | %41,4 | %89,1 | %86,0 |
| A+B | **C (tümü)** | CNN | **%34,4** | **0,335** | **%68,9** | %95,6 | %92,4 |
| A+B | **C (tümü)** | CNN, hedef normalizasyonu | %32,6 | 0,303 | %58,9 | %82,2 | %69,1 |

9 sınıfta şans düzeyi yaklaşık %11. Tüm sayılar `results/capraz_drone/*/metrics.json`, karışıklık matrisleri aynı klasörlerde.

**Sonuç: model drone'a özgü. Başka bir drone'da kullanılabilir değil.**

- Tek drone'da %89,5 olan CNN, görmediği drone'da **%26 civarına** düşüyor. Motor arızalarında (MF1–MF4) sınıf F1'i 0–0,25 arasında; model hangi motorun arızalı olduğunu artık bilemiyor.
- İkinci drone'u eğitime eklemek (A+B) C'de 9 sınıfı %34,4'e çıkarıyor. Asıl kazanç **pervane kesiklerinde**: C'de PC1 F1 0,74, PC2 F1 0,94. Motor arızaları yine 0,13–0,18'de kalıyor.
- A+B modeli C'de arızaların %95,6'sını yakalıyor, ama **normal uçuşların %92,4'ünü de arızalı sanıyor**. Yani "arıza var" çıktısı C'de hiçbir bilgi taşımıyor. (Normal/arızalı doğruluğu %85,9 görünüyor, ama bu yalnızca kayıtların 8/9'unun arızalı olmasından kaynaklanıyor.)
- Hedef normalizasyonu tutarlı bir iyileşme sağlamıyor: A → B'de +3 puan, A → C'de −4 puan. Sorun basit bir ses seviyesi/kazanç farkı değil.
- El yapımı FFT özellikleri (RF) her drone değişiminde neredeyse şans düzeyine iniyor.

**Neden?** (`cross_drone.py --exp analiz`)

![Droneler arası spektrum farkı](results/capraz_drone/analiz/drone_spektrum_farki.png)

- Normal uçuşta spektrumun ana tepesi A'da yaklaşık **280 Hz**, B ve C'de yaklaşık **240 Hz**'te; ikinci harmonik de 580 Hz yerine 530 Hz civarında. Bu tepeler motor/pervane dönüş hızından geliyor ve drone'dan drone'a değişiyor.
- Normal sınıfın ortalama log-mel profili için: droneler arası uzaklık (A-B 9,0; A-C 10,8; B-C 5,1), aynı drone içinde arızalı ile normal arasındaki ortalama uzaklığın (A 3,1; B 4,8; C 2,9) **2–3 katı**. Yani "hangi drone" farkı, "hangi arıza" farkından daha büyük.
- 17 el yapımı özellikten kaydın hangi drone'dan geldiği **%96,2** doğrulukla tahmin edilebiliyor (Random Forest, 5 katlı çapraz doğrulama).
- Model arızayı belirli frekans bantlarındaki desenlerle öğreniyor. Harmonikler başka bir drone'da kayınca aynı desen başka bantlara düşüyor. B ile C birbirine A'dan daha yakın (5,1), bu yüzden B'yi eklemek C'de yardımcı oluyor ama yetmiyor.

**Ne yapılabilir (denenmedi):** motor dönüş hızına göre normalize edilmiş özellikler (ör. spektrumu ana harmoniğe göre ölçekleme / order tracking), drone başına birkaç dakikalık normal uçuş kaydıyla kalibrasyon veya ince ayar, daha çok sayıda drone ile eğitim, frekans kaymasına karşı veri artırma (pitch shift). 3 drone'luk bu veri setiyle, görülmemiş bir drone'a genellemenin ancak 1 drone ile (C) test edilebildiğini de not etmek gerekir.

## Sınırlamalar

- **Drone'a özgü model.** Ana sonuçlar drone A ve mikrofon 1 ile. Başka bir drone'da 9 sınıf doğruluk %26–34'e, yanlış alarm %92'ye kadar çıkıyor (yukarıdaki "Farklı drone'a genelleme" bölümü). Sahada her drone tipi için ayrı veri/kalibrasyon gerekir.
- **Yankısız oda kaydı + yapay gürültü.** Gerçek açık hava uçuşunda rüzgâr, yankı ve mikrofon titreşimi var; gerçek sahada performans muhtemelen daha düşük olur.
- **Yanlış alarm oranı yüksek** (en katı testte %15,4). Sahada kullanmak için tek 0,5 sn'lik pencere yerine birkaç pencerenin oylamasıyla karar vermek, ya da arıza eşiğini doğrulama setinde ayarlamak gerekir.
- Arıza türleri, veri setindeki kontrollü arızalarla sınırlı (motor arızası, pervane kesiği). Rulman aşınması, gevşek gövde gibi arızalar veri setinde yok.

## Nasıl çalıştırılır

Windows + Python 3.12 (PowerShell). Linux/macOS'ta `.venv\Scripts\python.exe` yerine `.venv/bin/python` kullanın.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Veriyi indirin (drone A, 2,5 GB) ve yalnızca mikrofon 1 kayıtlarını çıkarın:

```powershell
mkdir data\raw; cd data\raw
curl.exe -L -C - -o drone_A.tar "https://zenodo.org/api/records/7779574/files/drone_A.tar/content"
tar -xf drone_A.tar "A/train/mic1" "A/valid/mic1" "A/test/mic1"
cd ..\..
```

Özellikleri hesaplayın (~3 dk), eğitin (bölünme başına ~12–17 dk, CPU) ve görselleri üretin:

```powershell
$env:PYTHONIOENCODING="utf-8"
.\.venv\Scripts\python.exe prepare.py --root data/raw/A --mic mic1
.\.venv\Scripts\python.exe train.py --epochs 20 --split blok      # resmi | grup | blok | arkaplan
.\.venv\Scripts\python.exe figures.py
```

Farklı drone'a genelleme (drone B ve C, her biri ~2,5 GB; önce `blok` modeli eğitilmiş olmalı):

```powershell
cd data\raw
curl.exe -L -C - -o drone_B.tar "https://zenodo.org/api/records/7779574/files/drone_B.tar/content"
curl.exe -L -C - -o drone_C.tar "https://zenodo.org/api/records/7779574/files/drone_C.tar/content"
tar -xf drone_B.tar "B/train/mic1" "B/valid/mic1" "B/test/mic1"
tar -xf drone_C.tar "C/train/mic1" "C/valid/mic1" "C/test/mic1"
cd ..\..
.\.venv\Scripts\python.exe prepare.py --root data/raw/B --mic mic1 --tag B
.\.venv\Scripts\python.exe prepare.py --root data/raw/C --mic mic1 --tag C
.\.venv\Scripts\python.exe cross_drone.py --exp a_to_bc --name a_to_bc
.\.venv\Scripts\python.exe cross_drone.py --exp ab_to_c --name ab_to_c   # CPU'da ~21 dk
.\.venv\Scripts\python.exe cross_drone.py --exp analiz --name analiz
```

Tek bir kaydı sınıflandırma (0,5 sn'den uzun kayıtlar pencerelere bölünür, olasılıkların ortalaması alınır):

```powershell
.\.venv\Scripts\python.exe predict.py kayit.wav --model models/cnn_blok.pt
```

## Dosyalar

| Dosya | Açıklama |
|---|---|
| `features.py` | STFT, mel filtre bankası, log-mel ve 17 el yapımı FFT özelliği (NumPy) |
| `prepare.py` | Dosya adlarından etiketleri çıkarır, özellikleri `data/features_*.npz` olarak kaydeder |
| `train.py` | FFT+RF temel modeli ve CNN; 4 bölünme; metrikler ve karışıklık matrisleri |
| `cross_drone.py` | Farklı drone'a genelleme deneyleri (A → B/C, A+B → C) ve alan kayması analizi |
| `predict.py` | Eğitilmiş CNN ile bir ses dosyasını sınıflandırır |
| `figures.py` | README görselleri |
| `results/` | Ölçülen metrikler (JSON), eğitim çıktıları, grafikler |
| `models/` | Eğitilmiş CNN ağırlıkları (`cnn_{bölünme}.pt`; repoda yok, `train.py` ile üretilir) |

## Atıf

Veri seti: W. Yi, J.-W. Choi, J.-W. Lee, *Sound-based drone fault classification using multitask learning*, 29th International Congress on Sound and Vibration (ICSV29), 2023. [arXiv:2304.11708](https://arxiv.org/abs/2304.11708) · [Zenodo](https://zenodo.org/records/7779574) · CC BY 4.0.
