import io, json
import streamlit as st
import tensorflow as tf

@st.cache_resource
def muat():
    model = tf.keras.models.load_model("model/cnn_banana_final.keras")
    with open("model/banana_class_labels.json") as f:
        return model, json.load(f)

st.title("🍌 PisangCek")
st.write("Cek tingkat kematangan pisang dari foto.")
model, labels = muat()
foto = st.file_uploader("Ambil atau pilih foto pisang",
                        type=["jpg", "jpeg", "png", "webp"])
if foto:
    img = tf.keras.utils.load_img(io.BytesIO(foto.getvalue()), target_size=(224, 224))
    x = tf.keras.utils.img_to_array(img)[None] / 255.0
    p = model.predict(x, verbose=0)[0]
    st.image(foto)
    st.success(f"{labels[p.argmax()]} ({p.max():.2%})")
    for nama, nilai in zip(labels, p):
        st.progress(float(nilai), text=f"{nama}: {nilai:.2%}")
