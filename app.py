from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load semua model
models = {
    "Matematika": joblib.load("model_prediksi_matematika.pkl"),
    "IPA": joblib.load("model_prediksi_ipa.pkl"),
    "IPS": joblib.load("model_prediksi_ips.pkl"),
    "B.Indonesia": joblib.load("model_prediksi_bindonesia.pkl"),
    "B.Inggris": joblib.load("model_prediksi_binggris.pkl"),
}

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json

    # input nilai semester sebelumnya
    input_features = np.array([
        data['Matematika'],
        data['IPA'],
        data['IPS'],
        data['B.Indonesia'],
        data['B.Inggris'],
        1 if data['Semester'].lower() == 'ganjil' else 2  # ubah ke angka agar model bisa baca
    ]).reshape(1, -1)


    hasil_prediksi = {}
    for mapel, model in models.items():
        hasil_prediksi[mapel] = float(model.predict(input_features)[0])

    return jsonify({
        "input": data,
        "prediksi_semester_berikutnya": hasil_prediksi
    })

if __name__ == '__main__':
    app.run(debug=True)
