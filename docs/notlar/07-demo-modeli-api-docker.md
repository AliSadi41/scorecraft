# 07 — Demo modeli, skorlama API'si ve Docker

## Sorun: gerçek modeli yayınlayamıyoruz
Home Credit verisi Kaggle yarışma kurallarına tabi: veri ve ondan satır satır türetilen şeyler
dağıtılamaz. Gerçek veriyle eğitilmiş bir modeli canlı demoya koymak gri bölge. Ayrıca modelin
"ezberlediği" bilgi teorik olarak geri çıkarılabilir. Bu yüzden **demoda gerçek veriyle eğitilmiş
model yok.**

## Çözüm: öğretmen–öğrenci (teacher–student)
1. **Öğretmen:** gerçek train kümesinde, yalnız demo formunun sorabildiği 18 özellikle bir skorkart.
2. **Sentetik başvurular:** `demo.py` içindeki elle seçilmiş dağılımlardan 50 000 başvuru
   (yaş düzgün dağılım, gelir log-normal, dış skor beta(5,5) vb.). Gerçek satır kopyalanmaz ya da
   yeniden örneklenmez; aralıklar yalnız kabaca makul olsun diye seçildi.
3. **Etiket:** her sentetik başvurunun temerrüt etiketi öğretmenin PD'sinden zarla çekilir
   (`y = rastgele < PD`).
4. **Öğrenci:** yayınlanan skorkart yalnız bu sentetik veriden öğrenir.

Sonuç (gerçek test kümesinde ölçüldü, `reports/demo_card.md`): öğretmen Gini **0,495**, yayınlanan
demo kartı Gini **0,480**. Öğrenci, öğretmenin seçtiği 11 özellikle öğretmenin performansının çok
yakınında. Öğrenci kendi özellik seçimini yapmıyor, öğretmeninkileri alıyor: ilk denemede
kendisi seçince, sentetik veride zayıf kalan özellikleri (bölge, vade, aktif kredi sayısı) IV
eşiğinin altında bulup atıyordu. Kart 8 hatta 6 özelliğe düşüyor, kredi tutarı skoru hiç
etkilemiyordu. Amaç öğretmeni taklit etmek olduğu için özellikler öğretmenden geliyor; korelasyon
ve katsayı işareti kuralları yine uygulanıyor.
Bu yönteme literatürde **model distillation** (bilgi damıtma) deniyor.

**Dikkat çeken bir sonuç:** demo kartında "önceki başvurusu yok" ve "çalışmıyor/emekli" en yüksek
puanı alıyor. Bu bir hata değil, gerçek veride de böyle: önceki başvurusu olmayanların temerrüt
oranı %6,0, olanlarınki %8,2; emeklilerde %5,4, diğerlerinde %8,7.

## Neden JSON puan tablosu, neden pickle değil?
- Bankada skorkart zaten bir **tablodur**: özellik → aralık → puan. Denetçi, risk komitesi ve
  yazılım ekibi aynı belgeyi okur.
- `pickle`/`joblib` dosyası Python ve kütüphane sürümüne bağlıdır. Ayrıca güvenilmeyen bir pickle
  dosyasını açmak kod çalıştırmak demektir.
- JSON kartı skorlamak için yalnız standart kütüphane yeter (`serving/card.py`): Docker imajı
  küçük kalır, numpy/sklearn/optbinning kurulmaz. Bunu bir test (`test_serving_has_no_heavy_imports`)
  garanti ediyor.
- **Eşlik testi:** JSON kartın verdiği PD, orijinal skorkart modelinin PD'siyle 1e-9 hassasiyetle
  aynı. Eksik değerler, görülmemiş kategoriler ve bin sınırına tam denk gelen değerler dahil.

Skordan PD'ye dönüş: `skor = offset + factor · ln(iyi/kötü oranı)`, buradan
`PD = 1 / (1 + exp((skor − offset) / factor))`. 600 puan = 50:1, her +20 puan oranı ikiye katlar.

## Eğitim / servis tutarlılığı (training–serving skew)
Gerçek projelerde en sık görülen hatalardan biri, özelliğin eğitimde bir türlü serviste başka türlü
hesaplanmasıdır (ör. oran eğitimde `kredi/gelir`, serviste `gelir/kredi`). Burada **tek fonksiyon**
var: `applicant.to_features`. Sentetik veri üretimi, API ve Streamlit demosu hepsi onu kullanıyor.
Tanımlar `sql/*.sql` ile aynı (ör. `CREDIT_TERM = taksit / kredi`).

## Girdi doğrulama: pydantic, 422
- `Applicant` şeması her alanın sınırını tanımlar: gelir > 0, yaş 18–75, taksit ≤ kredi,
  bilinmeyen gelir türü yok, fazladan alan yok (`extra="forbid"`).
- Geçersiz istek **422** döner ve hatalı alanın adını söyler. 500 dönmesi sunucu hatası demektir;
  kullanıcının hatası için 500 dönmek yanlış olur.
- Kart dosyası yoksa ya da sürümü yanlışsa uygulama **açılışta** hata verir, her istekte değil
  ("fail fast").

## Gerekçelerde ince bir nokta
Gerekçe = "o özellikte alınabilecek en iyi puan − alınan puan". İlk sürümde "en iyi puan"
hesabına Missing bini de giriyordu. "Önceki başvuru yok" bini en yüksek puanı aldığı için,
hiç reddedilmemiş birine bile "Previous applications were often refused" yazıyordu. Düzeltme:
en iyi puan yalnız gerçek binlerden alınır, çünkü "geçmişin olmaması" başvuranın ulaşabileceği bir
hedef değil. Aynı kural `explain.scorecard_reasons`'a da uygulandı. Not: `reports/model_report.md`
içindeki gerekçe tablosu eski kuralla üretilmişti; bir sonraki `train` çalıştırmasında güncellenir.

Son incelemede ikinci bir sorun çıktı: büro kaydı olmayan birine "High outstanding debt on other
credits" yazıyordu. Bunun nedeni Missing bininin puanının en iyi bandın altında kalmasıydı. Eksik
değer için artık ayrı bir metin var: "No credit bureau debt information", "No goods price given"
gibi (`reasons.MISSING_REASON_TEXT`). Gerekçe, başvuranın vermediği bir bilgiyi olgu gibi
söylememeli.

## Girdi kenar durumları: NaN ve Infinity
JSON standardında `NaN` ve `Infinity` yok, ama Python'un JSON ayrıştırıcısı bunları kabul ediyor.
İki sorun vardı:
- `Infinity` ve `1e309` (taşma → sonsuz) kabul ediliyordu, oranlar sonsuz ya da 0 oluyordu.
  Çözüm: `allow_inf_nan=False`.
- Bu sefer de 422 yanıtı reddedilen değeri geri yazmaya çalışıyor, NaN geçerli JSON olmadığı için
  500 dönüyordu. Çözüm: hata yanıtında yalnız alan ve mesaj kalıyor, girdinin kendisi yazılmıyor.

## Docker
- `python:3.12-slim` taban, yalnız `requirements-serve.txt` (FastAPI, uvicorn, pydantic; sürümler
  `uv export` ile kilit dosyasından).
- Yalnız `serving/` paketi ve kart JSON'u kopyalanır (`.dockerignore` her şeyi dışlar, sadece
  bunlara izin verir).
- Root olmayan kullanıcıyla çalışır; `HEALTHCHECK` `/health`'e bakar.
- Bu makinede Docker yok. İmaj GitHub Actions'ta build edilip `/health` ve örnek `/score` ile
  test ediliyor (CI `docker` işi).

Çalıştırma:
```bash
docker build -t scorecraft-api .
docker run -p 8000:8000 scorecraft-api
# http://localhost:8000/docs  → otomatik Swagger arayüzü
```

## Mülakat soruları
1. **Gerçek veriyle eğittiğin modeli neden yayınlamadın?** Veri lisansı. Öğretmen–öğrenci ile
   davranışı taşıdım, yayınlanan model gerçek satır görmedi. Ödünleşim: Gini 0,495 → 0,480.
2. **Model distillation nedir?** Büyük ya da erişimi kısıtlı bir modelin (öğretmen) çıktılarıyla,
   daha küçük ya da paylaşılabilir bir modeli (öğrenci) eğitmek.
3. **Training–serving skew'i nasıl önledin?** Tek özellik türetme fonksiyonu ve SQL ile aynı tanımlar.
   JSON kart ile orijinal model arasında eşlik testi.
4. **Modeli neden pickle olarak servis etmedin?** Sürüm bağımlılığı ve güvenlik. Skorkart doğası
   gereği bir tablo; JSON hem okunabilir hem bağımlılıksız.
5. **422 ile 500 farkı?** 422: istemcinin gönderdiği veri geçersiz. 500: sunucuda beklenmeyen hata.
   Doğrulama hatası 500'e düşmemeli.
6. **Bin sınırına tam denk gelen değer hangi bine girer?** Sol kapalı aralık `[alt, üst)`: sınır
   değeri üstteki bine girer. `bisect_right` ile optbinning'in davranışı birebir; test bunu
   doğruluyor.
7. **Missing değer nasıl puanlanır?** Eğitimde kendi bini var (`metric_missing="empirical"`), o
   binin WoE'siyle puanlanır. Görülmemiş kategori de Missing binine düşer.
