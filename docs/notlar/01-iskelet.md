# 01 — Proje iskeleti: neden böyle kurduk?

## Ne yaptık
- `uv` ile bir Python **paketi** kurduk (`src/scorecraft/`). Kod defterlerde (notebook) değil,
  içe aktarılabilir bir pakette duruyor.
- Python sürümü **3.12**'ye sabit (`.python-version`, `requires-python = ">=3.12,<3.13"`).
- Tüm bağımlılıklar `uv.lock` dosyasında birebir sürümleriyle kilitli.
- `ruff` (lint + biçim) ve `pytest` (test) kurallı.
- GitHub Actions her push'ta: kilitli ortamı kurar → lint → biçim kontrolü → testler.
- `data/` klasörü `.gitignore`'da: ham veri asla repoya girmez.

## Neden
- **Tekrar üretilebilirlik:** Bir başkası repoyu klonlayıp `uv sync` dediğinde benimle aynı
  kütüphane sürümlerini alır. Model sonuçları sürüme bağlı olabilir (ör. LightGBM).
- **3.12 neden, 3.15 değil:** LightGBM, SHAP gibi derlenmiş kütüphaneler en yeni Python'a
  hazır tekerlek (wheel) yayınlamakta gecikir. Kararlı sürüm seçmek kurulum derdini önler.
- **`src/` düzeni:** Testler, paketin *kurulmuş* hâlini test eder; "benim makinemde çalışıyordu"
  türü yol hatalarını yakalar.
- **CI ham veri olmadan çalışır:** Testler küçük, elle değerleri bilinen sentetik veriyle koşar.
  Böylece hem lisans kuralına uyarız hem de testler saniyeler içinde biter.
- **Veri repoda yok:** Kaggle yarışma kuralları veriyi yeniden dağıtmayı yasaklar.

## Mülakatta nasıl anlatırsın
> "Projeyi bir başkasının tek komutla aynı sonucu alabileceği şekilde kurdum: bağımlılıklar
> kilitli, Python sürümü sabit, her push'ta CI lint ve testleri çalıştırıyor. Veri lisansı
> gereği repoda değil; testler sentetik veriyle koşuyor."

## Olası sorular
1. **Notebook yerine neden paket?** Notebook keşif içindir; tekrar kullanılacak, test edilecek
   mantık pakette durmalı. Notebook'tan pakete `import` ederim.
2. **requirements.txt ile uv.lock farkı?** `requirements.txt` çoğu zaman yalnız doğrudan
   bağımlılıkları listeler; lock dosyası alt bağımlılıklar dahil her şeyin tam sürümünü sabitler.
3. **CI'da gerçek veri yoksa testler neyi kanıtlıyor?** Mantığın doğruluğunu: sentetik veride
   beklenen değerler elle hesaplanmış; SQL'in kenar durumları (boş geçmiş, sıfıra bölme) özellikle
   o veriye konmuş. Gerçek veride ayrıca satır sayısı ve hedef oranı kontrol ediliyor.
