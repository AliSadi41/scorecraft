# 06 — Red gerekçeleri (reason codes)

## Neden gerekli?
Reddedilen müşteriye **neden** reddedildiğini söylemek birçok ülkede yasal zorunluluk (ABD'de
ECOA/Reg B "adverse action notice", AB'de GDPR'ın otomatik kararlar maddesi; Türkiye'de de
bankalar şikâyet ve denetimde gerekçe göstermek zorunda). Ayrıca kredi analisti için de kararın
mantığını görmek gerekir.

## Skorkartta: kaybedilen puan
Her özellik için: **en iyi kutunun puanı − başvuranın aldığı puan**. En çok puan kaybettiren
3–4 özellik, gerekçe olarak verilir.
Gerçek örnek (`reports/scorecard_points.md`): `EXT_SOURCE_MEAN` için en iyi kutu (≥ 0,72) 45 puan,
en kötü kutu (< 0,25) 22 puan. En kötü kutudaki başvuran bu özellikten 23 puan kaybeder; bu en büyük
kayıpsa ilk gerekçe "Low external credit bureau scores" olur.
(Puan aralığı tek başına küçük görünüyor çünkü `EXT_SOURCE_1/2/3` de skorkartta; birbiriyle ilişkili
değişkenler etkiyi paylaşıyor.)
Her özelliğin en iyi kutusundaki bir başvuranın gerekçe listesi **boş** (testimiz bunu doğruluyor).

## LightGBM'de: SHAP
SHAP her tahmini, her özelliğin katkılarının toplamına ayırır (log-odds cinsinden):
`tahmin = ortalama + Σ katkıᵢ`. Riski **artıran** (pozitif) en büyük katkılar gerekçe olur.
`TreeExplainer` ağaç modelleri için kesin ve hızlı hesap yapar.

## Uygulamada dikkat ettiklerimiz
- Teknik sütun adı müşteriye gösterilmez: `REASON_TEXT` sözlüğü İngilizce, anlaşılır ifadeye çevirir.
- İki teknik özellik aynı ifadeye düşebilir (`DAYS_EMPLOYED` ve `EMPLOYED_YEARS` → "Short time in
  current employment"); aynı gerekçe iki kez yazılmaz (test var).
- Gerekçe olarak korunan özellik (cinsiyet) asla çıkamaz, çünkü modelde yok.

## Gerçek veride ne çıktı? (testte reddedilenlerin ana gerekçesi)
- Skorkart: %52 "dış skor 3 düşük", %44 "dış skor 2 düşük".
- LightGBM: %82 "dış kredi skorları düşük (ortalama)", sonra kart kullanım oranı, vade profili.
Dış skorlar (muhtemelen kredi bürosu skorları) en güçlü sinyal olduğu için gerekçelere de hâkim.
Gerçek bir bankada bu, "ana gerekçe hep aynı" sorununa yol açar — müşteriye daha faydalı ikinci/üçüncü
gerekçeyi de göstermek bu yüzden önemli.

## Mülakat soruları
1. **Skorkartta gerekçe nasıl üretilir?** Kaybedilen puan yöntemi: özellik başına en iyi puan − alınan puan.
2. **SHAP nedir?** Oyun teorisindeki Shapley değerlerine dayalı, tahmini özelliklere adil paylaştıran
   yöntem; katkıların toplamı tahmine eşittir.
3. **SHAP gerekçesi ile skorkart gerekçesi neden farklı olabilir?** Modeller farklı; ayrıca SHAP
   ortalama başvurana göre, kaybedilen puan ise en iyi kutuya göre ölçer.
4. **Gerekçede neye dikkat edersin?** Anlaşılır dil, tekrar yok, korunan özellik yok, müşterinin
   değiştirebileceği bir şeyi göstermesi tercih edilir.
