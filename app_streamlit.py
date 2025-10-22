import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
	page_title = "klasifikasi lemon",
	page_icon = ":lemon:"
)
model = joblib.load("klasifikasi_lemon.joblib")

st.title("belajar machine learning klasifikasi")
st.markdown("aplikasi untuk mendeteksi kualitas lemon")

diameter = st.slider("diameter", 45.0, 68.0, 50.0)
berat = st.slider("berat", 70.0, 145.0, 100.0)
tebal_kulit = st.slider("tebal kulit", 3.4, 6.0, 5.0)
kadar_gula = st.slider("kadar gula", 6.7, 8.6, 7.0)
asal_daerah = st.pills("asal daerah", ["California", "Malang", "Medan"], default="Malang")
warna = st.pills("warna", ["Hijau pekat", "Kuning kehijauan", "Kuning cerah"], default="Kuning kehijauan")
musim_panen = st.pills("musim panen", ["Puncak", "Akhir", "Awal"], default="Akhir")

if st.button("Prediksi", type="primary"):
	data_baru = pd.DataFrame([[57.1,105,3.7,8.4,"Kuning cerah", "California","Puncak"]], 
                         columns=["diameter", "berat", "tebal_kulit", "kadar_gula", "warna", "asal_daerah", "musim_panen"])
	prediksi = model.predict(data_baru)[0]
	presentase = max(model.predict_proba(data_baru)[0])
	st.success(f"model memprediksi {prediksi} dengan tingkat keyakinan {presentase*100:.2f}%")
	st.balloons()
st.divider()
st.caption("dibuat oleh satria")