# 03 — Skorkart: bankaların klasik modeli

## Skorkart nedir?
Her başvurana bir **puan** veren, puanın hangi özellikten geldiğini tablo hâlinde gösteren model.
Gerçek örnek (`reports/scorecard_points.md`): ortalama dış kredi skoru 0,25'in altında → 22 puan,
0,72'nin üstünde → 45 puan. Başvuranın puanı,
her özellikten aldığı puanların **toplamıdır**. Bankalar bunu sever çünkü:
- Kredi komitesi, denetçi ve regülatör (BDDK) tabloya bakıp modeli **anlayabilir**.
- Müşteriye "neden reddedildim?" sorusunun cevabı doğrudan tablodan çıkar.
- Model yıllarca kararlı çalışır; bir değişkenin etkisi beklenmedik biçimde ters dönmez
  (bunu kendiliğinden değil, işaret kontrolüyle garanti ediyoruz — aşağıda 6. adım).

## Adım adım nasıl kurduk (`src/scorecraft/scorecard.py`)

**1. Ön eleme.** Neredeyse tamamen boş (%1'den az dolu) veya tek değerli sütunlar atılır.
(Kütüphane tamamen boş sütunda çöküyordu — test yazarken yakaladık.)

**2. Optimal gruplama (binning).** Her sayısal değişken aralıklara bölünür; `optbinning` bu
aralıkları, gruplar arasındaki temerrüt oranları **tek yönlü** (monoton) artacak ya da azalacak
şekilde optimizasyonla seçer. Eksik değerler kendi grubunda durur ("Missing" kutusu).
Kategorik değişkenlerde benzer riskli kategoriler birleştirilir.

**3. WoE (Weight of Evidence).** Her kutuya bir sayı:
`WoE = ln( kutudaki iyilerin payı / kutudaki kötülerin payı )`.
WoE > 0 → kutu ortalamadan güvenli, WoE < 0 → riskli. Model ham değer yerine WoE görür; böylece
aykırı değerler, eksikler ve doğrusal olmayan ilişkiler tek hamlede çözülür.

**4. IV (Information Value).** Bir değişkenin ne kadar ayırt edici olduğu:
`IV = Σ (iyi payı − kötü payı) · WoE`. Kural-ı kararı: < 0,02 işe yaramaz, 0,02–0,1 zayıf,
0,1–0,3 orta, > 0,3 güçlü. IV'si 0,02'nin altındakiler elenir.

**5. Korelasyon elemesi.** Birbirine çok benzeyen (WoE korelasyonu ≥ 0,8) iki değişkenden
yalnız IV'si yüksek olan kalır; aksi hâlde lojistik regresyonun katsayıları kararsızlaşır.
En fazla 20 değişken (işaret kontrolünden sonra 17 kaldı).

**6. Lojistik regresyon + işaret kontrolü.** WoE'ler üzerinde: `logit(PD) = α + Σ βᵢ · WoEᵢ`.
Yüksek WoE = güvenli olduğu için **her β negatif olmalı**. İlk sürümde 3 değişken
(`BUR_SUM_DEBT`, `AGE_YEARS`, `NAME_INCOME_TYPE`) birbiriyle ilişkili başka değişkenler yüzünden
**pozitif** katsayı aldı: puan tablosunda en güvenli borç grubu en riskliden *daha az* puan alıyordu.
Hiçbir denetçi böyle bir tabloyu onaylamaz. Gözden geçirmede yakalandı; düzeltme: ters işaretli
değişkenlerden en zayıfını (IV'si en düşük) çıkar, yeniden eğit, tüm işaretler doğru olana kadar
tekrarla. Sonuç: 17 değişken, doğrulama Gini'si 0,509 → 0,508 (bedeli neredeyse sıfır).
Testimiz bu durumu bilerek üreten sentetik bir veriyle (bastırıcı / suppressor değişken) kontrol ediyor.

**7. Puan ölçekleme (PDO).** Olasılığı puana çeviririz:
- `puan = offset + factor · ln(iyi:kötü oranı)`
- `factor = 20 / ln 2` → oran **iki katına** çıkınca puan **20 artar** (PDO = points to double the odds)
- `offset`, 50:1 oranı tam **600 puana** denk gelecek şekilde seçilir.
Lojistik regresyon toplamsal olduğu için puan her özelliğe dağıtılabilir:
`puanᵢ = −factor · (βᵢ · WoEᵢ + α/k) + offset/k`. Testimiz: özellik puanlarının toplamı,
olasılıktan hesaplanan puanla ±1 içinde.

## Dikkat ettiğimiz tuzaklar
- **Eksik değerin puanı:** Kütüphane skorlarken eksiğe varsayılan olarak WoE = 0 (nötr) veriyordu.
  Oysa eksik grubunun kendi riski var. `metric_missing="empirical"` ile eksik değer kendi kutusunun
  WoE'sini alıyor — bunu da test ediyoruz.
- **Sızıntı:** Gruplama ve WoE yalnız **eğitim** kümesinde öğrenilir.
- **Eğitimde görülmemiş kategori:** Veri hazırlığında (`make_splits`) eksik değere çevrilir ve
  "Missing" kutusuna düşer. Eğitimde o değişkende hiç eksik yoksa bu kutu boştur, WoE'si 0 (nötr)
  olur; puan tablosunda temerrüt oranı "–" gösterilir (boş kutu için "%0 risk" yazmak yanıltıcı olurdu).

## Mülakat soruları
1. **WoE nedir, neden ham değer yerine WoE?** Kutunun iyi/kötü payı oranının logaritması.
   Doğrusal olmayan ilişkiyi doğrusallaştırır, eksik ve aykırı değeri doğal ele alır, yorumlanır.
2. **IV ile özellik seçimi nasıl?** IV ayırt edicilik ölçüsü; eşiğin altını eleriz, sonra korelasyonla.
3. **Neden monoton gruplama?** "Gelir arttıkça risk önce düşüp sonra yükselir" gibi açıklanamayan
   desenler genelde aşırı öğrenmedir; regülatör de mantıklı, açıklanabilir bir ilişki ister.
4. **PDO nedir?** Oranı iki katına çıkaran puan farkı. Bizde 20; 600 puan = 50:1.
5. **Skorkart neden hâlâ kullanılıyor, GBM daha güçlüyken?** Açıklanabilirlik, regülasyon,
   kararlılık ve kolay uygulanma. Çoğu banka GBM'i "challenger" olarak yanında tutar.
6. **Lojistik regresyonda katsayının işareti?** optbinning'de yüksek WoE = güvenli olduğu için
   katsayılar negatif *olmalı*. Çoklu doğrusallık bir katsayıyı pozitife çevirebilir; bu yüzden
   eğitimden sonra işaretleri kontrol edip ters olanı çıkarıyorum. Mülakatta "skorkartını nasıl
   doğruladın?" sorusuna iyi bir cevap.
