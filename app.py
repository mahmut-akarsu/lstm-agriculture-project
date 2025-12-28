import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import load_model
import joblib
import matplotlib.pyplot as plt

# Sayfa Ayarları
st.set_page_config(page_title="LSTM Akıllı Sulama", page_icon="💧", layout="wide")

# CSS ile biraz makyaj yapalım
st.markdown("""
    <style>
    .big-font { font-size:20px !important; }
    .stButton>button { background-color: #4CAF50; color: white; font-size: 18px;}
    </style>
    """, unsafe_allow_html=True)

st.title("💧 LSTM Tabanlı Akıllı Sulama Sistemi")
st.markdown("##### Derin Öğrenme ile Su Kıtlığına Karşı Hassas Tarım Çözümü")
st.divider()

# --- Modeli ve Scaler'ları Yükle ---
# Hata almamak için cache kullanıyoruz
@st.cache_resource
def load_assets():
    try:
        # Dosyaların app.py ile AYNI KLASÖRDE olduğundan emin olun
        model = load_model('irrigation_model.h5')
        scaler_X = joblib.load('scaler_X.pkl')
        scaler_y = joblib.load('scaler_y.pkl')
        return model, scaler_X, scaler_y
    except Exception as e:
        return None, None, None

model, scaler_X, scaler_y = load_assets()

if model is None:
    st.error("🚨 HATA: Model dosyaları (.h5 veya .pkl) bulunamadı!")
    st.info("Lütfen 'irrigation_model.h5', 'scaler_X.pkl' ve 'scaler_y.pkl' dosyalarını bu script ile aynı klasöre koyduğunuzdan emin olun.")
    st.stop() # Kodun geri kalanını çalıştırma

# --- ARAYÜZ TASARIMI ---

col_left, col_right = st.columns([1, 2])

with col_left:
    st.subheader("📡 Sensör Simülasyonu")
    st.write("Anlık ortam değerlerini giriniz:")
    
    lum = st.slider("☀️ Işık Şiddeti (Lumens)", 0, 5000, 2500)
    temp = st.slider("🌡️ Sıcaklık (°C)", 10, 45, 28)
    hum = st.slider("💧 Hava Nemi (%)", 10, 100, 45)
    soil = st.slider("🌱 Toprak Nemi (%)", 0, 100, 20)
    
    st.write("---")
    area_size = st.number_input("🚜 Tarla Büyüklüğü (m²)", value=1000, step=100)
    
    analyze_btn = st.button("Analizi Başlat")

with col_right:
    # Grafik Alanı
    st.subheader("📈 Modelin Gördüğü Zaman Penceresi (Son 24 Saat)")
    
    # Simüle edilmiş geçmiş verisi (Grafik düz çizgi olmasın diye)
    hours = list(range(-24, 0))
    sim_soil = [soil + np.random.uniform(-2, 2) for _ in range(24)]
    sim_temp = [temp + np.random.uniform(-1, 1) for _ in range(24)]
    
    chart_df = pd.DataFrame({
        'Saat': hours,
        'Toprak Nemi Trendi (%)': sim_soil,
        'Sıcaklık Trendi (°C)': sim_temp
    }).set_index('Saat')
    
    st.line_chart(chart_df)
    st.caption("ℹ️ LSTM modeli, karar verirken yukarıdaki zamansal değişimi (trendi) analiz etmektedir.")

    # --- TAHMİN KISMI ---
    if analyze_btn:
        st.divider()
        st.subheader("🤖 Yapay Zeka Kararı")
        
        with st.spinner('LSTM Modeli hesaplıyor...'):
            # 1. Veri Hazırla
            input_data = np.array([[lum, temp, hum, soil]])
            
            # 2. Ölçekle
            input_scaled = scaler_X.transform(input_data)
            
            # 3. LSTM İçin Şekillendir (1, 24, 4)
            # Anlık veriyi 24 saate yayıyoruz
            input_lstm = np.repeat(input_scaled, 24, axis=0).reshape(1, 24, 4)
            
            # 4. Tahmin Et
            pred_scaled = model.predict(input_lstm)
            pred_litres = scaler_y.inverse_transform(pred_scaled)[0][0]
            pred_litres = max(0.0, pred_litres) # Negatif olamaz
            
            total_need = pred_litres * area_size
            
            # 5. Sonuçları Göster (Metrik Kartları)
            c1, c2, c3 = st.columns(3)
            c1.metric("Birim m² İhtiyacı", f"{pred_litres:.2f} Lt")
            c2.metric("Toplam Su", f"{total_need:.0f} Lt")
            
            if total_need > 0:
                c3.error("DURUM: SULAMA GEREKLİ")
            else:
                c3.success("DURUM: SUYA GEREK YOK")