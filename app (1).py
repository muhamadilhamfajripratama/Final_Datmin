import streamlit as st
import pandas as pd
import joblib

# Load model SUPERVISED dan scaler
model = joblib.load('model_logreg.pkl')
scaler = joblib.load('scaler.pkl')

st.title("🌍 Sistem Prediksi Skala Konflik Global")
st.write("Sistem Cerdas menggunakan Hybrid Machine Learning (K-Means Clustering ➔ Logistic Regression).")
st.divider()

col1, col2 = st.columns(2)

with col1:
    duration = st.number_input("Durasi Konflik (Hari)", min_value=1, max_value=10000, value=100)
    military_deaths_a = st.number_input("Estimasi Korban Militer A", min_value=0, value=5000)
    military_deaths_b = st.number_input("Estimasi Korban Militer B", min_value=0, value=5000)

with col2:
    economic_loss = st.number_input("Kerugian Ekonomi (Miliar USD)", min_value=0.0, value=10.0)
    refugees = st.number_input(
        "Jumlah Pengungsi (Juta Jiwa)",
        min_value=0.0,
        max_value=300.0,
        value=1.5,
        help="Masukkan dalam satuan JUTA jiwa. Contoh: 1.5 berarti 1.500.000 pengungsi."
    )
    civilian_deaths = st.number_input("Estimasi Korban Sipil", min_value=0, value=2000)

st.divider()

if st.button("Prediksi Klasifikasi Klaster", type="primary"):

    if refugees > 100:
        st.warning(
            f"⚠️ Nilai pengungsi ({refugees:,.0f} juta jiwa) sangat besar dan tidak realistis "
            "dibanding skala populasi dunia. Pastikan satuannya benar (Juta Jiwa, bukan Jiwa langsung)."
        )

    # Urutan fitur SAMA PERSIS dengan saat training model
    input_data = pd.DataFrame([[
        duration, military_deaths_a, military_deaths_b,
        civilian_deaths, economic_loss, refugees
    ]], columns=[
        'Duration_Days', 'Military_Deaths_A', 'Military_Deaths_B',
        'Civilian_Deaths', 'Economic_Loss_USD_Billions', 'Refugees_Millions'
    ])

    # Skala input
    input_scaled = scaler.transform(input_data)

    # PREDIKSI DENGAN LOGISTIC REGRESSION (SUPERVISED)
    # Hasil prediksi sekarang otomatis berwujud kata: "RINGAN", "MENENGAH", atau "BERAT"
    hasil_prediksi = model.predict(input_scaled)[0]
    probabilitas = model.predict_proba(input_scaled)[0]

    persentase_yakin = max(probabilitas) * 100

    st.metric(label="Tingkat Keyakinan Model (Probabilitas Regresi)", value=f"{persentase_yakin:.2f}%")

    # LOGIC KLASIFIKASI LANGSUNG MENGGUNAKAN TEKS DARI MODEL
    if hasil_prediksi == "BERAT":
        st.error(f"🔴 **Prediksi: KLASTER SKALA {hasil_prediksi}**")
        st.write("---")
        st.write("📌 **Kenapa masuk kategori ini?**")
        st.write("Algoritma mendeteksi kombinasi angka yang ekstrem (sangat tinggi dibandingkan rata-rata global). Karakteristik ini sangat identik dengan pola *Perang Penuh (Full-Scale War)* berskala internasional.")

    elif hasil_prediksi == "MENENGAH":
        st.warning(f"🟡 **Prediksi: KLASTER SKALA {hasil_prediksi}**")
        st.write("---")
        st.write("📌 **Kenapa masuk kategori ini?**")
        st.write("Algoritma mendeteksi dampak destruktif tingkat menengah. Karakteristik ini biasanya merujuk pada pola perang proksi, tensi militer regional, atau pemberontakan bersenjata tingkat nasional.")

    elif hasil_prediksi == "RINGAN":
        st.info(f"🟢 **Prediksi: KLASTER SKALA {hasil_prediksi}**")
        st.write("---")
        st.write("📌 **Kenapa masuk kategori ini?**")
        st.write("Algoritma mendeteksi bahwa dampak dari parameter yang dimasukkan relatif minim. Karakteristik ini merupakan pola khas dari *Skirmish* (bentrokan perbatasan singkat) atau ketegangan diplomasi tanpa eskalasi militer fatal.")

    with st.expander("Lihat Rincian Probabilitas Algoritma (Supervised)"):
        # Looping dinamis agar probabilitas tidak tertukar kelasnya
        classes = model.classes_
        for i, class_name in enumerate(classes):
            st.write(f"- Probabilitas diprediksi ke Skala {class_name}: {probabilitas[i]*100:.2f}%")
