# Öğrenci Gelişim ve Başarı Sınıflandırma Paneli

- **Ad Soyad:** Nevruz Çavdar *(öğrenci numaranızı buraya ekleyin)*
- **GitHub Deposu:** https://github.com/nevruzcavdar/ogrencigelisim
- **Canlı Streamlit Uygulaması:** *(Streamlit Community Cloud'da yayınladıktan sonra `https://....streamlit.app` bağlantısını buraya ekleyin)*

## Proje Tanımı

Bu uygulama, öğrencilerin dönem sonu sınavları gelmeden önce çalışma alışkanlıkları, devamsızlık, geçmiş ders tekrarları, aile ve okul destek durumları gibi özelliklere bakarak akademik destek ihtiyacını (**`Yeterli / Başarılı`** veya **`Destek Gerekli`**) sınıflandıran uçtan uca bir veri bilimi ve makine öğrenmesi web uygulamasıdır.

Uygulama 6 sekmeden oluşur:
1. **Veri Özeti:** Problem tanımı, veri seti şekli, özet istatistikler ve hedef sınıf dağılımı.
2. **Veri Görselleştirme:** Saçılım grafiği, histogram ve kutu grafiği ile yorumlar.
3. **Ön İşleme:** Eksik değer kontrolü, korelasyon ısı haritası, ayrıklaştırma (binning), kategorik kodlama, ölçekleme ve veri sızıntısı (data leakage) açıklaması.
4. **Özellik Önemi:** Eğitim seti üzerinde Random Forest özellik önemi ve hedefle korelasyon analizi.
5. **Sınıflandırma Modeli:** Sızıntısız `scikit-learn Pipeline` ile `RandomForestClassifier` ve `KNeighborsClassifier` eğitimi, test seti doğruluğu (Accuracy) ve hata oranı (Error Rate).
6. **Tahmin Yap:** Yeni bir öğrenci profili girerek canlı tahmin ve sınıf olasılıkları alma.

## Veri Seti

- **Adı:** Student Performance Dataset (`data/student-por.csv`, 649 satır)
- **Kaynak:** UCI Machine Learning Repository — Cortez, P. & Silva, A. (2008)
- **Bağlantı:** https://archive.ics.uci.edu/dataset/320/student+performance
- **Hedef Değişken:** `Basari_Durumu` (`G3 >= 12` ise `Yeterli / Başarılı`, aksi halde `Destek Gerekli`). Erken tahmin yapabilmek ve hedef sızıntısını önlemek için `G1`, `G2` ve `G3` sütunları tahminleyici olarak kullanılmamıştır.

## Yerel Bilgisayarda Çalıştırma

1. Depoyu klonlayın veya klasöre girin:
   ```bash
   git clone https://github.com/nevruzcavdar/ogrencigelisim.git
   cd ogrencigelisim
   ```
2. Gerekli paketleri kurun:
   ```bash
   python -m pip install -r requirements.txt
   ```
3. Uygulamayı başlatın:
   ```bash
   streamlit run app.py
   ```

## Referanslar (References)

- Cortez, P., & Silva, A. (2008). *Using Data Mining to Predict Secondary School Student Performance*. UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/320/student+performance
- Streamlit Documentation (`st.tabs`, `st.sidebar`, `st.form`, `st.cache_data`, `st.cache_resource`): https://docs.streamlit.io
- Scikit-learn Documentation (`Pipeline`, `ColumnTransformer`, `RandomForestClassifier`, `KNeighborsClassifier`): https://scikit-learn.org/stable/
- Seaborn & Matplotlib Documentation: https://seaborn.pydata.org/

## Yapay Zeka Kullanım Beyanı (AI Use Statement)

Bu projede kod yapısının düzenlenmesi, `scikit-learn Pipeline` ile veri sızıntısız modelleme akışının kurulması ve Streamlit arayüz bileşenlerinin oluşturulması aşamalarında **Antigravity (Gemini)** yapay zeka asistanından yardım alınmıştır. Üretilen tüm kodlar yerel ortamda `streamlit` ve `python` ile çalıştırılarak sözdizimi, veri sızıntısı kontrolleri ve model doğruluk çıktıları açısından bizzat doğrulanmıştır.
