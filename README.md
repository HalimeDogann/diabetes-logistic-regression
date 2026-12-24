# Lojistik Regresyon ile Diyabet Risk Tahmini

**Halime Doğan – 2026**

Bu depo, aynı başlıklı kitap bölümündeki Pima Indians Diabetes uygulamasının tekrarlanabilir Python analizini içerir. Çalışma, veri setinde kayıtlı ikili sonuç değişkeninin sınıflandırılmasına dayanmaktadır. Özgün araştırmada beş yıllık süre içerisinde diyabet gelişiminin tahmin edilmesi amaçlanmış olmakla birlikte, kullanılan CSV dosyasında bireysel takip süreleri ve tanı tarihleri bulunmadığından zamana bağlı risk tahminleri ayrıca değerlendirilmemiştir. Model eğitim ve araştırma amaçlıdır; klinik tanı aracı olarak kullanılmamalıdır.

## Dosyalar

| Dosya | İçerik |
| --- | --- |
| [diabetes_logistic_regression.ipynb](diabetes_logistic_regression.ipynb) | Baştan sona çalıştırılmış analiz defteri, tablolar ve dört Türkçe şekil |
| [requirements.txt](requirements.txt) | Doğrulama ortamındaki Python paket sürümleri |
| [LICENSE](LICENSE) | Özgün analiz kodunun MIT lisansı |

## 1. Veri setini edinme

- Kaynak: **Pima Indians Diabetes CSV**, Kaggle, kumargh/pimaindiansdiabetescsv.
- İndirme sayfası: https://www.kaggle.com/datasets/kumargh/pimaindiansdiabetescsv?resource=download
- Kaggle sayfasındaki indirme seçeneğini kullanın. İndirilen ZIP arşivini açın; içerisindeki başlıksız CSV dosyasını kullanın.
- Asıl deneyde kullanılan yerel dosya adı `pima-indians-diabetes (1).csv` idi. Dosya adı değişebilir; defter içeriği SHA-256 ile doğrular ve doğru CSV'yi otomatik bulur.
- Özgün dosyanın boyutu: 24.045 bayt. 768 satır, 9 sütun; 500 negatif ve 268 pozitif kayıt.
- SHA-256: `c1e0f7d59d2e366cff1ab9fee1796e1e381ea5da64c6d96ef4baabf1eda5f238`.
- Satır sonları LF'ye dönüştürülmüş ise doğrulanan SHA-256: `6bfe5d0f379d17a0e0819b996407e3c09bf80febd4287f2ed212190dfff154af`. Defter yalnızca satır sonu farklılığını kabul eder.
- Veri seti bu depoya eklenmemiştir; üçüncü taraf verisinin kullanımı ve dağıtımı kendi lisans koşullarına tabidir.

## 2. Google Colab ile çalıştırma

1. Bu depodaki `diabetes_logistic_regression.ipynb` dosyasını indirin (GitHub dosya sayfasında ham dosyayı indirme seçeneği).
2. https://colab.research.google.com/ adresinde **Dosya → Not defteri yükle** seçeneğini kullanarak defteri açın.
3. Sol taraftaki Dosyalar panelinden Kaggle CSV dosyasını yükleyin. Dosyayı `/content` ana dizininde tutun. Alternatif olarak defterin veri yükleme hücresindeki dosya seçme ekranını kullanın.
4. Sürüm uyumu için isteğe bağlı olarak `requirements.txt` dosyasını da aynı dizine yükleyin. İlk hücreden önce geçici bir kod hücresi ekleyip şu komutu çalıştırın:

   ```python
   %pip install -r /content/requirements.txt
   ```

   Yükleme sonunda gerekiyorsa çalışma zamanını yeniden başlatın. Colab sürümü sabitlenen paketleri desteklemiyorsa uyumlu Python 3.12 ortamı kullanın; farklı sürümlerde küçük sayısal farklılıklar oluşabilir. Defterin ilk hücresi kurulu paket sürümlerini gösterir.
5. **Çalışma zamanı → Tümünü çalıştır** seçeneğini kullanın. Hücreleri atlamayın. Özellikle `model`, `X_train` ve `best_model` değişkenleri sıralı olarak oluşturulmaktadır.
6. Son hücredeki kitap karşılaştırma tablosunu kontrol edin. Şekiller ve tablolar ayrıca `analiz_ciktilari/` klasörüne 300 DPI PNG ve CSV olarak kaydedilir.
7. Defterin çıktılarını temizlemeden kaydedin. Colab oturumu sıfırlanırsa CSV'yi yeniden yükleyin ve tüm hücreleri tekrar çalıştırın.

### Yerel Jupyter alternatifi

Python 3.12 ortamında aşağıdaki komutlarla paketleri ve Jupyter arayüzünü kurun:

```bash
python -m pip install -r requirements.txt
python -m pip install notebook ipykernel
python -m notebook
```

CSV dosyasını defterin bulunduğu dizine koyun. Defteri açıp Python çekirdeğini seçin ve tüm hücreleri sırasıyla çalıştırın.

## 3. Deneysel düzen

| Parametre | Değer |
| --- | --- |
| Eğitim / test | %80 / %20; tabakalı ayırma |
| Rastgelelik | random_state=42 |
| Eksik ölçüm | Glucose, BloodPressure, SkinThickness, Insulin, BMI sütunlarında 0 → NaN |
| Pipeline | SimpleImputer(strategy='median') → StandardScaler → LogisticRegression |
| Düzenlileştirme | L2 (scikit-learn 1.8 varsayılanı; önceki penalty='l2' ile eşdeğer) |
| Çözücü | lbfgs |
| Maksimum iterasyon | 1000 |
| Izgara | C = 0,01; 0,1; 1; 10; 100 |
| Çapraz doğrulama | StratifiedKFold, n_splits=5, shuffle=True, random_state=42 |
| Model seçim ölçütü | ROC-AUC |
| Sınıflandırma eşiği | 0,50 |
| Sınıf ağırlığı / yeniden örnekleme | Kullanılmadı |

Ön işleme istatistikleri her çapraz doğrulama katında sadece ilgili eğitim kısmından öğrenilir. En iyi model tüm eğitim kümesine yeniden uydurulur. Test kümesi model seçiminde kullanılmaz. Katsayılar eğitilen modelin `coef_` özniteliğinden, odds oranları ise yuvarlanmamış katsayıların üstelinden elde edilir.

## 4. Yeniden üretilebilirlik kontrolü

Doğrulama 17.12.2026 tarihinde özgün çalışmada kullanılan, kullanıcının daha önce yüklediği CSV kopyası üzerinde gerçekleştirilmiştir. Karşılaştırma kaynağı kitap bölümünün sağlanan son Word sürümüdür. Defterin 12 kod hücresi temiz bir Python 3.12.16/IPython sürecinde kaynak sırasıyla çalıştırılmış, dört PNG şekil ve tüm analitik çıktılar deftere kaydedilmiştir. Çalışma ortamında Jupyter çekirdeğinin soket bağlantısı kısıtlı olduğundan IPython hücre yürütücüsü kullanılmıştır. Doğrudan Google Colab oturumunda yeniden çalıştırma ve Kaggle'dan yeni indirme bu doğrulama kapsamında yapılmamıştır. Veri içeriği kontrolü sonraki indirmelerin eşdeğer olup olmadığını belirler.

### Temel sonuçlar (Tablo 4, Şekil 2–3 ve model seçimi)

| Ölçüt | Kitap | Yeniden hesaplanan | Durum |
| --- | ---: | ---: | --- |
| Eğitim gözlem sayısı | 614 | 614 | Eşleşti |
| Test gözlem sayısı | 154 | 154 | Eşleşti |
| En iyi C | 0,1 | 0,1 | Eşleşti |
| Çapraz doğrulama ROC-AUC | 0,8444 | 0,8444 | Eşleşti |
| Test ROC-AUC | 0,8104 | 0,8104 | Eşleşti |
| Doğru negatif | 80 | 80 | Eşleşti |
| Yanlış pozitif | 20 | 20 | Eşleşti |
| Yanlış negatif | 28 | 28 | Eşleşti |
| Doğru pozitif | 26 | 26 | Eşleşti |
| Doğruluk | 0,6883 | 0,6883 | Eşleşti |
| Kesinlik | 0,5652 | 0,5652 | Eşleşti |
| Duyarlılık | 0,4815 | 0,4815 | Eşleşti |
| Özgüllük | 0,8000 | 0,8000 | Eşleşti |
| F1 skoru | 0,5200 | 0,5200 | Eşleşti |

Karışıklık matrisi (satır: gerçek; sütun: tahmin; sıra: 0, 1):

```text
[[80 20]
 [28 26]]
```

### Sıfır değer sayıları ve yüzdeleri (Tablo 2)

| Değişken | Kitap (n) | Hesaplanan (n) | Kitap (%) | Hesaplanan (%) | Durum |
| --- | ---: | ---: | ---: | ---: | --- |
| Glukoz | 5 | 5 | 0,65 | 0,65 | Eşleşti |
| Diyastolik kan basıncı | 35 | 35 | 4,56 | 4,56 | Eşleşti |
| Deri kıvrım kalınlığı | 227 | 227 | 29,56 | 29,56 | Eşleşti |
| İnsülin | 374 | 374 | 48,70 | 48,70 | Eşleşti |
| Beden kütle indeksi | 11 | 11 | 1,43 | 1,43 | Eşleşti |

### Regresyon katsayıları ve odds oranları (Tablo 5)

| Değişken | Kitap β | Hesaplanan β | Kitap OR | Hesaplanan OR | Durum |
| --- | ---: | ---: | ---: | ---: | --- |
| Glukoz | 1,0190 | 1,0190 | 2,7705 | 2,7705 | Eşleşti |
| Beden kütle indeksi | 0,5799 | 0,5799 | 1,7858 | 1,7858 | Eşleşti |
| Gebelik sayısı | 0,3220 | 0,3220 | 1,3799 | 1,3799 | Eşleşti |
| Aile öyküsüne dayalı diyabet yatkınlık göstergesi | 0,2103 | 0,2103 | 1,2340 | 1,2340 | Eşleşti |
| Yaş | 0,1576 | 0,1576 | 1,1707 | 1,1707 | Eşleşti |
| Deri kıvrım kalınlığı | 0,0673 | 0,0673 | 1,0696 | 1,0696 | Eşleşti |
| İnsülin | -0,0033 | -0,0033 | 0,9967 | 0,9967 | Eşleşti |
| Diyastolik kan basıncı | -0,0041 | -0,0041 | 0,9960 | 0,9960 | Eşleşti |

Tüm Tablo 2 değerleri, temel 14 kontrol, Tablo 4 değerleri ve Tablo 5'teki 16 katsayı/OR sayısı kitapta verilen hassasiyette eşleşmiştir. Hesaplamalar yuvarlanmamış değerlerle yapılmıştır; yuvarlama yalnızca gösterim içindir. Şekil 1 yeni çizilmiş çalışma akışıdır; Şekil 2–4 analitik sonuçlardan oluşturulmuştur. Önceki şekillerin piksel düzeyinde görünümü değil sonuçların sayısal eşdeğerliği doğrulanmıştır.

## 5. Sınırlılıklar ve lisans

Çalışma tek veri setine ve belirli bir örnekleme dayanır. Eksik veriler, sınıf dengesizliği, düşük duyarlılık ve dış doğrulama yokluğu sonuçların genellenebilirliğini sınırlar. Kalibrasyon, güven aralıkları ve katsayıların istatistiksel anlamlılığı değerlendirilmemiştir. Bu yazılım klinik karar aracı değil, araştırma ve eğitim uygulamasıdır.

- Kod: MIT (bkz. LICENSE).
- Veri: Kaggle kaynağının kendi koşulları geçerlidir; MIT lisansı veri setini kapsamaz.
- Kod için atıf: Doğan, H. (2026). *Lojistik regresyon ile diyabet risk tahmini* [Python kodu]. GitHub. https://github.com/HalimeDogann/diabetes-logistic-regression
