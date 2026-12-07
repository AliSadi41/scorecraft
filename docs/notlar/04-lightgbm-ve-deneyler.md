# 04 — LightGBM, Optuna ve MLflow: "challenger" model

## Neden ikinci bir model?
Bankalarda yaygın düzen: açıklanabilir **champion** (skorkart) + daha güçlü **challenger** (GBM).
Challenger, skorkartın kaçırdığı etkileşimleri yakalar; aradaki fark "ne kadar performans bırakıyoruz?"
sorusunu sayıya döker. Karar ikisinin karşılaştırmasıyla verilir.

## LightGBM nasıl çalışır (kısaca)
- **Gradient boosting:** Sığ karar ağaçları sırayla eklenir; her yeni ağaç öncekilerin hatasını düzeltir.
- **Eksik değer ve kategorik:** LightGBM ikisini de doğrudan işler (eksik için en iyi yönü kendisi öğrenir).
- **Erken durdurma (early stopping):** En fazla 5 000 ağaç; doğrulama AUC'si 200 tur iyileşmezse durur.
  Ağaç sayısını elle seçmeyiz, aşırı öğrenmeyi önleriz.

## Monotonik kısıt — iş mantığını modele zorlamak
`EXT_SOURCE_1/2/3/MEAN` (dış kredi skorları) için kısıt: **skor artarken risk asla artamaz**.
Neden? Kısıtsız GBM, veri gürültüsünden "skor 0,71 → 0,72 olunca risk artıyor" gibi saçma dalgalar
öğrenebilir. Müşteriye "skorunuz yükseldi ama puanınız düştü" denemez. Testimiz: diğer her şey
sabitken dış skor 0'dan 1'e çıkarken tahmin edilen PD hiç artmıyor.

## Optuna — hiperparametre araması
30 deneme, TPE (önceki denemelerden öğrenen akıllı arama), `seed=42`. Aranan:
öğrenme hızı, yaprak sayısı, yaprakta en az örnek, satır/sütun örnekleme, L2 düzenlileştirme.
Amaç: **doğrulama** AUC'si. Test kümesi aramaya hiç girmez.

## MLflow — deney defteri
Her eğitim bir "run": parametreler (ör. `num_leaves`), metrikler (valid/test Gini, KS, PSI, eşik,
onay oranı, kâr). Kayıt yeri `mlruns/mlflow.db` (SQLite; git dışı). Görmek için:
`uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db` → tarayıcıda karşılaştırma.
(MLflow 3.18 eski dosya tabanlı kaydı reddetti; SQLite'a geçtik.)

## Mülakat soruları
1. **Boosting ile random forest farkı?** RF ağaçları bağımsız ve paralel (ortalama alır, varyansı düşürür);
   boosting ağaçları sıralı ve her biri öncekinin hatasına odaklanır (yanlılığı düşürür).
2. **Erken durdurmayı neye göre yaptın?** Doğrulama AUC'si; test asla değil.
3. **Monotonik kısıt performansı düşürmez mi?** Biraz düşürebilir; karşılığında açıklanabilirlik,
   kararlılık ve iş mantığıyla tutarlılık kazanırız. Bankada bu takas genelde kabul edilir.
4. **Hiperparametre aramasında sızıntı riski?** Aramayı test kümesinde yaparsan test skoru iyimser olur.
   Biz doğrulamada aradık, testi bir kez kullandık.
5. **MLflow neden?** Hangi ayarla hangi sonucun alındığı kayıtlı; tekrar üretilebilirlik ve
   ekip içinde karşılaştırma için.
6. **GBM'i neden doğrudan üretime koymadın?** Açıklanabilirlik ve regülasyon. SHAP ile gerekçe
   üretiyoruz ama skorkart tablosu kadar şeffaf değil; challenger olarak tutmak güvenli yol.
