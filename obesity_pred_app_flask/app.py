from flask import Flask, render_template, request
import pickle
import pandas as pd

label_map = {
    0: "Insufficient Weight",
    1: "Normal Weight",
    2: "Overweight Level I",
    3: "Overweight Level II",
    4: "Obesity Type I",
    5: "Obesity Type II",
    6: "Obesity Type III"
}


app = Flask(__name__)

# Load model and helpers
model = pickle.load(open("model.pkl", "rb"))
features = pickle.load(open("features.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Numerical inputs
        age = float(request.form["Age"])
        height = float(request.form['Height'])
        weight = float(request.form['Weight'])
        fcvc = int(request.form["FCVC"])
        ncp = int(request.form["NCP"])
        ch2o = int(request.form["CH2O"])
        faf = int(request.form["FAF"])
        tue = int(request.form["TUE"])

        # Calculate BMI
        height_m = height / 100
        bmi = weight / (height_m ** 2)

        # Binary / encoded inputs
        gender = int(request.form["Gender"])
        family = int(request.form["family_history_with_overweight"])
        favc = int(request.form["FAVC"])
        smoke = int(request.form["SMOKE"])
        scc = int(request.form["SCC"])
        caec = int(request.form["CAEC"])
        calc = int(request.form["CALC"])

        mtrans = request.form["MTRANS"]

        # Scale Age & BMI (same scaler as training)
        scaled = scaler.transform([[age, bmi]])
        age, bmi = scaled[0]

        # One-hot transport
        mtrans_dict = {
            "MTRANS_Automobile": 0,
            "MTRANS_Bike": 0,
            "MTRANS_Motorbike": 0,
            "MTRANS_Public_Transportation": 0,
            "MTRANS_Walking": 0
        }
        mtrans_dict[f"MTRANS_{mtrans}"] = 1

        input_data = {
            "Age": age,
            "BMI": bmi,
            "Gender": gender,
            "family_history_with_overweight": family,
            "FAVC": favc,
            "FCVC": fcvc,
            "NCP": ncp,
            "CAEC": caec,
            "SMOKE": smoke,
            "CH2O": ch2o,
            "SCC": scc,
            "FAF": faf,
            "TUE": tue,
            "CALC": calc,
            **mtrans_dict
        }

        df = pd.DataFrame([input_data])[features]

        pred_class = model.predict(df)[0]
        prediction = label_map.get(pred_class, "Unknown Category")


        return render_template("result.html", prediction=prediction)

    except Exception as e:
        return render_template("error.html", error=str(e))

if __name__ == "__main__":
    app.run(debug=True)
