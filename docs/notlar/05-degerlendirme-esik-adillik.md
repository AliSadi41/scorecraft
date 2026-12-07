# 05 — Değerlendirme, kâra dayalı eşik ve adillik

## Sonuçlar (test kümesi, 46.127 başvuru — yalnız bir kez skorlandı)

| Model | Gini (valid) | Gini (test) | KS | Brier | PSI |
|---|---|---|---|---|---|
| Skorkart | 0,508 | 0,506 | 0,378 | 0,0682 | 0,0002 |
| LightGBM | 0,565 | 0,565 | 0,426 | 0,0660 | 0,0008 |

Yorum:
- **Valid ≈ test** (0,508 → 0,506; 0,565 → 0,565): aşırı öğrenme yok, test kümesine sızıntı yok.
- LightGBM skorkarttan ~0,06 Gini önde: açıklanabilirlik için "bıraktığımız" performans bu kadar.
  Bankacılıkta bu fark genelde kabul edilebilir bulunur; karar iş birimiyle konuşulur.
- Sonuçlar bu veri setinde beklenen aralıkta (skorkart 0,45–0,55, GBM 0,52–0,60). Gini 0,65+ çıksaydı
  bunu başarı değil **sızıntı şüphesi** sayacaktık.

## Metrikler ne anlatıyor?
- **Gini (= 2·AUC − 1):** Sıralama gücü. Rastgele bir kötü başvuranın, rastgele bir iyiden daha riskli
  görülme olasılığıyla ilgili. 0 = rastgele, 1 = mükemmel.
- **KS:** İyi ve kötülerin kümülatif skor dağılımları arasındaki en büyük fark. Bankalarda
  "skor iyiyi kötüden ne kadar ayırıyor" diye raporlanır.
- **Brier:** Olasılık hatası (tahmin − gerçek)² ortalaması; kalibrasyonu da ölçer.
- **Kalibrasyon:** "PD'si %10 dediğimiz grupta gerçekten ~%10 temerrüt var mı?" Grafikte noktalar
  köşegen üzerinde — iki model de iyi kalibre. Fiyatlama ve karşılık (IFRS 9) hesabı için şart:
  sıralama doğru ama olasılık yanlışsa beklenen zarar yanlış hesaplanır.
- **PSI:** Eğitimdeki skor dağılımı ile yeni dönemin skor dağılımı arasındaki kayma.
  < 0,10 kararlı, 0,10–0,25 izlenmeli, > 0,25 model yenilenmeli. Bizde ~0,001 (aynı dönem verisi
  olduğu için beklenen). Üretimde aylık izlenecek metrik budur.

## Kâra dayalı eşik
Onay kuralı: **PD ≤ eşik → onay**. Onaylanan her kredi için gerçekleşen sonuç:
- iyi ödediyse: `+ marj × kredi tutarı` (varsayılan marj %15)
- temerrüde düştüyse: `− LGD × kredi tutarı` (LGD %45 — Basel'in teminatsız kredi varsayımı)

Eşik **doğrulama** kümesinde kârı en yükseğe çıkaran değer olarak seçildi, sonra testte uygulandı.

**Güzel bir sağlama:** Tek bir başvuru için onay ancak beklenen kâr pozitifse mantıklı:
`(1 − PD)·marj − PD·LGD > 0` → `PD < marj / (marj + LGD) = 0,15 / 0,60 = 0,25`.
Veriden bulunan eşik 0,23 (skorkart) ve 0,25 (GBM) — teoriye çok yakın. Bu, modellerin PD'lerinin
**iyi kalibre** olduğunun da işareti (kalibrasyon bozuk olsaydı veri bambaşka bir eşik seçerdi).
Skorkartın 0,23 seçmesi normal: kâr eğrisi tepede çok düz, 0,23 ile 0,25 arasındaki fark küçük.

| Model | Eşik | Onay oranı | Onaylananlarda kötü oranı |
|---|---|---|---|
| Skorkart | 0,23 | %94,3 | %6,7 |
| LightGBM | 0,25 | %94,3 | %6,4 |

**Duyarlılık:** Marj %5 olsaydı eşik 0,10'a iner, onay oranı ~%74–76'ya düşerdi. Varsayım
sonucu güçlü biçimde değiştiriyor → gerçek bankada marj, fonlama maliyeti ve operasyon gideri
finans ekibinden alınmalı. Raporda 4 marj için tablo var.

**Neden onay oranı bu kadar yüksek?** Veri, Home Credit'in **zaten kredi verdiği** başvurulardan
oluşuyor (reddedilenlerin sonucu bilinmez). Yani model önceden elenmiş bir kitleyi yeniden sıralıyor.
Gerçek başvuru akışında onay oranı daha düşük olur. Buna **reject inference** problemi denir —
README'de sınırlama olarak yazdık.

## Adillik
Cinsiyet modele girmedi; seçilen eşikte gruplara bakıldı:

| Grup | Onay (skorkart) | AIR | Onaylananlarda kötü oranı |
|---|---|---|---|
| Kadın | %95,4 | 1,00 | %5,9 |
| Erkek | %92,2 | 0,97 | %8,3 |

- **AIR (adverse impact ratio)** = grubun onay oranı / en yüksek onay oranı. ABD'de yaygın
  "dört-beşte-bir kuralı": < 0,80 ise kırmızı bayrak. Bizde 0,97 → onay oranlarında belirgin fark yok.
- **Ama dikkat:** Aynı eşikte onaylanan erkeklerin gerçekleşen kötü oranı daha yüksek (%8,3 / %5,9).
  Model cinsiyeti görmediği için erkeklerin riskini bir miktar **düşük** tahmin ediyor olabilir.
  Adilliğin tek bir tanımı yok: "eşit onay oranı" ile "eşit kalibrasyon" çoğu zaman aynı anda sağlanamaz.
  Mülakatta bunu bilmek çok değerli.

## Mülakat soruları
1. **Accuracy neden yok?** %92'yi "herkes öder" diyen boş model de alır. Sıralama (Gini/KS) ve
   kalibrasyon (Brier, kalibrasyon eğrisi) bakarız.
2. **Gini ve KS farkı?** Gini tüm dağılım boyunca sıralama; KS tek bir noktadaki en büyük ayrışma.
3. **Eşiği nasıl seçtin?** Doğrulamada gerçekleşen kârı maksimize eden PD; testte bir kez uyguladım.
   Teorik başabaş `marj/(marj+LGD)` = 0,25'e çok yakın çıktı (0,23–0,25).
4. **PSI nedir, ne zaman alarm?** Dağılım kayması; 0,25 üstü yenileme sinyali.
5. **Modelin adil olduğunu nasıl gösterirsin?** Korunan özelliği modele koymam, ama kararları
   grup bazında raporlarım: onay oranı (AIR), onaylananlarda kötü oranı, kalibrasyon.
6. **Reject inference nedir?** Reddedilenlerin ödeyip ödemeyeceğini bilmediğimiz için modelin yalnız
   onaylananlardan öğrenmesi; yeni başvuru akışında yanlılık yaratır.
7. **Varsayımların sonucu ne kadar etkiliyor?** Marj %5 → %25 arasında onay oranı %74'ten %99'a
   değişiyor; bu yüzden duyarlılık tablosu raporun parçası.
