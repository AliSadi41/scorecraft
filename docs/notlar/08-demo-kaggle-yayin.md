# 08 — Streamlit demo, Kaggle skoru, model kartı, yayın

## Streamlit demo
- `app/streamlit_app.py`: solda form, sağda karar, skor, PD, gerekçeler ve "en iyi banda göre
  kaybedilen puan" grafiği. İki hazır örnek var: düşük ve yüksek risk.
- Skoru **aynı süreçte** hesaplıyor (API'yi çağırmıyor). Streamlit Community Cloud ücretsiz ama
  yanında ayrı bir API sunucusu çalıştıramıyor. Aynı JSON kart ve aynı `to_features` kullanıldığı
  için sonuç API ile birebir aynı.
- Kartın kullanmadığı alanlar formda "not used by this card" diye işaretli. Demo kartı 18 adaydan
  8 özellik seçti; yaş, gelir ve bölge gibi alanlar skoru değiştirmiyor. Bunu gizlemek, kullanıcıya
  "gelirimi değiştirdim, skor değişmedi" şaşkınlığı yaşatırdı.
- Test: `streamlit.testing.v1.AppTest` uygulamayı tarayıcısız çalıştırır, düğmeye basar ve çıktıyı
  okur. Düşük risk onaylanmalı, yüksek risk reddedilmeli, geçersiz girdi hata mesajı vermeli.
- Görsel kontrolde iki sorun çıktı ve düzeltildi: dar ekranda kırpılan metinler, ve bütün çubukları
  60–70 arasında olan, bir şey anlatmayan bir puan grafiği.

## Kaggle geç gönderim
- `python -m scorecraft submit`: LightGBM, Kaggle'ın etiketsiz test kümesi (48 744 başvuru).
  Kategoriler **train**'deki seviyelerle hizalanıyor (`load_kaggle_test`); bilinmeyen değer NaN.
- Sonuç: **private AUC 0,7749, public AUC 0,7817** (Gini 0,550 / 0,563). Kendi test kümemizde
  AUC 0,782 (Gini 0,565). Bağımsız bir doğrulama: tutulan test kümesindeki sonuç şans eseri değil.
- **Public / private farkı:** Kaggle test kümesinin bir kısmı yarışma sırasında görünen sıralama
  (public), geri kalanı final sıralaması (private) için kullanılır. Public skora göre aşırı ayar
  yapan ekipler private'ta düşer ("leaderboard overfitting"). Biz hiçbir ayarı Kaggle skoruna göre
  yapmadık: tek gönderim.
- Yarışmanın kazananları ~0,806 private AUC'ye ulaştı; büyük ensemble'lar ve yüzlerce özellikle.
  Hedefimiz sıralama değil, açıklanabilir ve doğru değerlendirilmiş bir model (spec: hedef dışı).

## Model kartı (`reports/model_card.md`)
Google'ın "Model Cards" önerisi: modelin ne için olduğu, ne için **olmadığı**, hangi veriyle
eğitildiği, metrikler, adillik ve sınırlamalar tek sayfada. Bankalarda bunun karşılığı model
dokümantasyonu ve model risk yönetimidir (ABD'de SR 11-7, AB'de EBA kılavuzları); doğrulama ekibi
modeli bu belge üzerinden inceler.

## Yayın akışı
- Kod `faz3` dalında geliştirildi, `main`'e birleştirildi. CI `main`'de testleri, ruff'ı ve
  Docker imajını (build + `/health` + örnek `/score`) çalıştırıyor.
- Streamlit Cloud: repo + dal + `app/streamlit_app.py`, Python 3.12. Bağımlılıklar
  `app/requirements.txt`'den geliyor (`uv export --only-group demo`), uygulama klasöründeki dosya
  kökteki `uv.lock`'tan önce okunuyor.

## Mülakat soruları
1. **Kaggle skorun neden kendi test skorundan biraz düşük?** Farklı örneklem (Kaggle test kümesi
   ayrı bir dönem ya da örneklem olabilir); 0,782 → 0,775 küçük ve beklenen bir fark. Aşırı uyum
   belirtisi değil.
2. **Public ve private leaderboard farkı nedir?** Yukarıda. Tek gönderimle public'e göre ayar yok.
3. **Neden demo API'yi değil, kartı doğrudan kullanıyor?** Barındırma kısıtı; ikisi aynı kodu
   paylaştığı için sonuçlar aynı.
4. **Model kartında neden "kapsam dışı kullanım" var?** Modelin yanlış yerde kullanılmasını önlemek:
   bu model gerçek kredi kararı için doğrulanmadı.
5. **Demo kartı neden 18 özellikten yalnız 8'ini kullanıyor?** IV eşiği, korelasyon filtresi ve
   katsayı işareti kontrolü zayıf ya da tekrarlayan özellikleri eledi. Daha az özellik, neredeyse
   aynı Gini (0,476 vs öğretmen 0,495).
