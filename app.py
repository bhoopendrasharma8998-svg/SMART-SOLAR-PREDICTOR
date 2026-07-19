from flask import Flask, render_template, request
import joblib
import math
import pandas as pd  # Yahan pandas add kiya h taaki ML error na aaye

app = Flask(__name__)

model = joblib.load('solar_ml_model.pkl')

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    if request.method == 'POST':
        house_size = int(request.form.get('house_size', 2))
        fans = int(request.form.get('fans', 0))
        lights = int(request.form.get('lights', 0))
        tv = int(request.form.get('tv', 0))
        fridge = int(request.form.get('fridge', 0))
        ac = int(request.form.get('ac', 0))
        temperature = float(request.form.get('temperature', 35.0))
        sun_hours = float(request.form.get('sun_hours', 5.5))

        total_appliance_load = (fans * 70) + (lights * 20) + (tv * 100) + (fridge * 200) + (ac * 1500)
        bhk_buffer = {1: 200, 2: 500, 3: 800, 4: 1200}.get(house_size, 500)
        total_load_w = total_appliance_load + bhk_buffer

        input_data = pd.DataFrame(
            [[house_size, total_load_w, temperature, sun_hours]],
            columns=['BHK', 'Load_W', 'Temp_C', 'Sun_Hours']
        )
        
        
        predicted_capacity = model.predict(input_data)[0]
        
        
        required_capacity_kw = math.ceil(predicted_capacity * 2) / 2
        required_capacity_kw = max(1.0, required_capacity_kw)

        
        panel_count = math.ceil((required_capacity_kw * 1000) / 500)

        
        if temperature > 40:
            panel_type = "Monocrystalline PERC (Ideal for High Heat - Rajasthan/Gujarat weather)"
        else:
            panel_type = "Polycrystalline / Half-Cut Mono"

        result = {
            'total_load': total_load_w,
            'capacity': required_capacity_kw,
            'panels': panel_count,
            'panel_type': panel_type,
            'temp': temperature,
            'sun_hours': sun_hours
        }

    return render_template('index.html', result=result)

if __name__ == '__main__':
    app.run(debug=True)