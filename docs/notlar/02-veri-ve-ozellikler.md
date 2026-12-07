# 02 — Veri ve özellikler: 7 tablodan tek satıra

## Veri nasıl bir yapıda?

```
application_{train,test}   1 satır = 1 başvuru (SK_ID_CURR), hedef: TARGET (1 = temerrüt)
 ├── bureau                 diğer bankalardaki krediler (SK_ID_BUREAU)
 │    └── bureau_balance    o kredilerin aylık durumu (0, 1..5 gecikme kovası, C kapalı, X bilinmiyor)
 └── previous_application   Home Credit'e önceki başvurular (SK_ID_PREV)
      ├── installments_payments   taksit ödemeleri (vade günü vs. ödeme günü)
      ├── POS_CASH_balance        POS/nakit kredilerin aylık durumu
      └── credit_card_balance     kredi kartlarının aylık durumu
```

Gerçek sayılar: 307.511 etiketli başvuru (+48.744 Kaggle testi), temerrüt oranı **%8,07**.
Alt tablolarda toplam ~60 milyon satır var (yalnız bureau_balance 27 milyon).

## Ne yaptık?

1. CSV → Parquet (DuckDB). Parquet sütun bazlı ve sıkıştırılmış; SQL sorguları çok daha hızlı.
2. Her alt tablo için bir SQL dosyası (`sql/*.sql`) — her biri **başvuran başına tek satır** üretir.
3. Hepsi başvuru tablosuna `LEFT JOIN ... USING (SK_ID_CURR)` ile bağlanır → 356.255 × 159.
4. Cinsiyet ayrı dosyaya (`protected.parquet`), modelde yok.
5. Etiketli veri %70 / %15 / %15 eğitim / doğrulama / test olarak, hedef oranı korunarak bölünür.

## Kritik kararlar ve nedenleri

**Önce topla, sonra birleştir.** Bir başvuranın 10 bureau kredisi, her kredinin 50 aylık kaydı
varsa ham JOIN 500 satır üretir; ortalamalar ve sayımlar şişer. Bu yüzden `bureau_balance`
önce kredi düzeyinde (`SK_ID_BUREAU`), sonra başvuran düzeyinde toplanır. Test:
"her başvuru final tabloda tam bir kez".

**LEFT JOIN, INNER değil.** Başvuranların %14'ünün kredi bürosu kaydı yok. INNER JOIN
onları silerdi — üstelik bu grup **daha riskli** (%10,2 temerrüt, kayıtlılarda %7,7).
"Geçmişi yok" bilgisinin kendisi bir sinyal; `HAS_BUREAU` bayrağı bu yüzden var.
Sayım sütunları (kredi sayısı vb.) 0'a, oran/ortalama sütunları NULL'a çevrilir:
"0 kredisi var" doğrudur, "ortalama borcu 0" değildir.

**365243 anomalisi.** `DAYS_EMPLOYED = 365243` (~1000 yıl) gerçek bir değer değil, veri setinin
"çalışmıyor / emekli" kodu (%18). NULL'a çevirip `FLAG_EMPLOYED_ANOM` bayrağı ekledik.
Bu grubun temerrüt oranı **daha düşük** (%5,4) — çoğu emekli ve düzenli maaş alıyor.
Bayrak olmasa model bu bilgiyi kaybederdi; NULL'a çevirmesek "1000 yıllık çalışan" gibi saçma
bir değer ölçeği bozardı.

**Sıfıra bölme.** Tüm oranlar `x / NULLIF(y, 0)`. Kart limiti 0 olan birinin "kullanım oranı"
tanımsızdır (NULL), sonsuz değildir. Test: tabloda hiç `inf` yok.

**`C` ve `X` durumları.** Kredi bürosu aylık durumunda `C` = kredi kapanmış, `X` = bilinmiyor.
İkisi de gecikme hakkında bilgi taşımaz: ne "gecikmesiz" sayıldılar ne de gecikme oranının paydasına
girdiler. İlk sürümde `C` paydadaydı; 13,6 milyon "kapalı" ay, 7,5 milyon gerçek "gecikmesiz" aydan
fazla olduğu için eski kredisi olanların gecikme oranı yapay olarak sulanıyordu. Gözden geçirmede
yakalandı ve testle sabitlendi.

**Parçalı ödemeler.** Bir taksit birden çok satırda (ör. 600 + 400) ödenebiliyor. İlk sürüm her
satırı ayrı taksit sayıyordu, bu yüzden her parça "eksik ödendi" görünüyordu: oran %9,5 çıkıyordu,
gerçekte %0,6. Düzeltme: önce taksit düzeyinde (`SK_ID_PREV`, `NUM_INSTALMENT_VERSION`,
`NUM_INSTALMENT_NUMBER`) ödemeleri topla, sonra başvurana indir. Ders: bir tablonun "1 satırı neyi
temsil ediyor?" sorusunu her zaman sor — satır ≠ olay olabilir.

**Cinsiyet neden ayrı?** Kadın ve erkek temerrüt oranları farklı (%7,0 / %10,1). Model bunu
kullanırsa ayrımcılık yapmış olur (yasal ve etik sorun). Modelden çıkarıyoruz ama saklıyoruz,
çünkü sonra "modelin kararları gruplar arasında adil mi?" diye **kontrol etmek** için lazım.
(Not: Modelden çıkarmak tek başına yetmez — başka değişkenler cinsiyeti dolaylı taşıyabilir.
O yüzden kontrol ayrıca yapılacak.)

**Katmanlı bölme.** Pozitif sınıf %8 olduğu için rastgele bölmede kümeler arasında oran oynayabilir.
`stratify=TARGET` ile üç kümede de tam %8,07. Sabit `seed=42` → her çalıştırmada aynı bölünme.
Test kümesine model seçimi bitene kadar **dokunmuyoruz** — EDA bile yalnız eğitim kümesinde
(`train_rows`) yapılıyor; yoksa "hangi değişken güçlü" kararını test verisine bakarak vermiş oluruz.

## EDA'dan ilk bulgular (`reports/data_summary.md`)
- En güçlü tek değişkenler dış kredi skorları (`EXT_SOURCE_*`, ortalamaları Gini 0,43).
  En düşük ondalıkta temerrüt %22,8, en yüksekte %2,1.
- Kart kullanım oranı güçlü (Gini 0,26) ama yalnız kartı olanlarda ölçülüyor — seçilim etkisine dikkat.
- 159 sütunun 45'inde eksik oranı %50'nin üstünde (çoğu konut bilgisi) → skorkartta WoE ile
  "eksik" ayrı bir grup olarak ele alınacak.

## Mülakatta nasıl anlatırsın
> "Yedi ilişkisel tabloyu DuckDB'de SQL ile başvuru düzeyine indirdim. Satır çoğalmasını önlemek
> için önce alt düzeyde topladım, geçmişi olmayan başvuranları kaybetmemek için LEFT JOIN kullandım
> ve bunu ayrı bir bayrakla modele verdim. Veri setindeki 365243 kodunu anomali bayrağına
> çevirdim — o grup aslında daha az riskli çıktı. Cinsiyeti modelden çıkarıp yalnız adillik
> kontrolü için sakladım. Tüm bu kenar durumlar, değerleri elle hesaplanmış sentetik veriyle test ediliyor."

## Olası sorular ve kısa cevaplar
1. **Neden pandas değil de SQL?** 60 milyon satırı belleğe almadan, sütun bazlı motorla saniyeler
   içinde toplar; bankalarda veri zaten SQL'de durur, sorgular okunabilir ve gözden geçirilebilir.
2. **JOIN çoğalması nedir, nasıl önledin?** Bire-çok ilişkide satırlar katlanır. Önce alt düzeyde
   GROUP BY, sonra anahtar üzerinden birleştirme; tekillik testiyle doğruladım.
3. **Eksik değeri neden doldurmadın?** Eksiklik bilgi taşıyor (ör. büro kaydı yok → daha riskli).
   Ağaç modelleri NULL'u doğrudan kullanır, skorkartta "eksik" ayrı WoE grubu olur.
4. **Accuracy neden kullanılmaz?** %92 doğruluğu "herkes öder" diyen boş model de alır.
   AUC/Gini (sıralama gücü) ve KS (iyi–kötü ayrışması) kullanılır.
5. **Gini nedir?** Gini = 2·AUC − 1. Bankacılıkta skorkart gücü genelde Gini ile raporlanır.
6. **Veri sızıntısı (leakage) riski nerede?** Hedefe dayalı dönüşümler (WoE gibi) tüm veride fit
   edilirse test bilgisi modele sızar. Bu yüzden bölünmeyi şimdiden sabitledik; dönüşümler yalnız
   eğitim kümesinde öğrenilecek.
7. **Cinsiyeti çıkarmak adilliği garanti eder mi?** Hayır; vekil değişkenler (proxy) olabilir.
   Bu yüzden kararların gruplara göre onay/kötü oranları ayrıca raporlanacak.
8. **Neden test kümesine dokunmuyorsun?** Model seçimini doğrulama kümesinde yapıyoruz; test yalnız
   en sonda bir kez, gerçekçi performans tahmini için kullanılır.
9. **Projede bulduğun bir veri hatası?** Parçalı taksit ödemeleri: satır düzeyinde hesaplayınca
   eksik ödeme oranı 17 kat şişiyordu. Taksit düzeyinde toplayıp düzelttim, testle sabitledim.
10. **Veri neden repoda yok?** Kaggle yarışma kuralları veriyi yeniden dağıtmayı yasaklıyor;
   repoda yalnız kod ve özet (agregat) istatistikler var.
