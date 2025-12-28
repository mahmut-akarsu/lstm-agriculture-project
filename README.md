# 💧 LSTM Tabanlı Akıllı Sulama Sistemi

Bu proje, toprak nemi, sıcaklık, hava nemi ve ışık şiddeti gibi sensör verilerini kullanarak gelecekteki sulama ihtiyacını tahmin etmek için bir LSTM (Long Short-Term Memory) derin öğrenme modeli kullanır. Proje, kullanıcıların tahmin sonuçlarını interaktif bir şekilde görebilmesi için Streamlit ile geliştirilmiş bir web arayüzü sunar.

## 🚀 Özellikler

- **LSTM Derin Öğrenme Modeli:** Zamana bağlı verilerdeki (time-series) trendleri analiz ederek hassas tahminler yapar.
- **İnteraktif Web Arayüzü:** Streamlit kullanılarak geliştirilen arayüz, kullanıcıların sensör verilerini simüle etmesine ve anında sonuç almasına olanak tanır.
- **Gerçek Zamanlı Simülasyon:** Farklı tarla büyüklükleri ve anlık hava koşulları için sulama ihtiyacını (litre cinsinden) hesaplar.
- **Kolay Kurulum ve Kullanım:** Proje, standart Python kütüphaneleri ile hızlıca ayağa kaldırılabilir.

## 🛠️ Kurulum

Projeyi yerel makinenizde çalıştırmak için aşağıdaki adımları izleyin.

**1. Projeyi Klonlayın**

```bash
# Projeyi klonlayın (eğer bir git repositorisindeyse)
# git clone <repository-url>

# Proje dizinine gidin
# cd derin_ogrenme_lstm_project
```
Eğer projeyi zip olarak indirdiyseniz, dosyaları bir klasöre çıkarın ve o klasörün içine girin.

**2. Sanal Ortam Oluşturun ve Aktif Edin**

Python projelerinde bağımlılıkları yönetmek için sanal bir ortam (virtual environment) kullanmak en iyi pratiktir.

```bash
# Sanal ortamı oluşturun
python -m venv env

# Sanal ortamı aktif hale getirin
# Windows için:
.\env\Scripts\activate

# macOS/Linux için:
source env/bin/activate
```

**3. Gerekli Kütüphaneleri Yükleyin**

Projenin ihtiyaç duyduğu tüm kütüphaneler `requirements.txt` dosyasında listelenmiştir.

```bash
pip install -r requirements.txt
```
*Not: Kurulum sırasında `tensorflow` gibi büyük kütüphanelerin indirilmesi biraz zaman alabilir.*

## 🏃‍♂️ Çalıştırma

Kurulum tamamlandıktan sonra, aşağıdaki komut ile web uygulamasını başlatabilirsiniz:

```bash
streamlit run app.py
```

Bu komutu çalıştırdıktan sonra, terminalde size verilen yerel ağ adresini (genellikle `http://localhost:8501`) kopyalayıp tarayıcınıza yapıştırarak uygulamaya erişebilirsiniz.

## 📂 Proje Dosyaları

- **`app.py`**: Streamlit web uygulamasını içeren ana Python betiğidir. Arayüzü oluşturur, kullanıcıdan girdileri alır ve modeli çalıştırır.
- **`irrigation_model.h5`**: Sulama tahmini yapmak için eğitilmiş Keras/TensorFlow LSTM modelini içeren dosyadır.
- **`scaler_X.pkl`**: Modelin girdi verilerini (ışık, sıcaklık, nem vb.) ölçeklendirmek için kullanılan `scikit-learn` Scaler nesnesidir.
- **`scaler_y.pkl`**: Modelin çıktı verisini (sulama miktarı) orijinal birimine geri dönüştürmek için kullanılan `scikit-learn` Scaler nesnesidir.
- **`requirements.txt`**: Projenin çalışması için gerekli olan Python kütüphanelerinin listesidir.
- **`soil_moisture.csv`**: Modelin eğitimi için kullanılmış olabilecek ham veri setidir.
- **`processed_irrigation_data.csv`**: Modelin eğitimi için işlenmiş ve temizlenmiş veri setidir.
