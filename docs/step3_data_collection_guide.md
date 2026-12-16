# Step 3: Live MQTT Dashboard & CSV Data Collection Guide

## What Is MQTT? (In 2 Simple Sentences)
Think of **MQTT** like YouTube:
- Your **ESP32 in Wokwi** is the creator — every 1 second it **publishes** a tiny JSON packet of sensor numbers to a channel name (called a **Topic**, e.g. `crowd_stampede/student01/zone1/telemetry`) on a free public server (`broker.hivemq.com`).
- Your **Live Dashboard** on your PC **subscribes** to that exact same Topic — so every sensor reading appears on your screen immediately AND saves automatically to `data/crowd_simulation_data.csv`!

## How to Collect a Great Balanced ML Dataset (~600–800 Rows in 10 Minutes)
To train accurate Machine Learning models in Step 4, your CSV should include examples of **all 4 crowd situations**:

1. **Class 0 — Safe (~150+ rows):**
   - Keep `pot_density` low (`0.0–1.8 p/m²`), `pot_noise` low (`40–65 dB`), `imu1` calm (`0 g`), normal temp (`26–31 °C`). Move sliders slightly so values look natural.
2. **Class 1 — Moderate (~150+ rows):**
   - Move `pot_density` to `2.0–3.4 p/m²`, raise `pot_noise` slightly (`65–78 dB`), trigger `us_entry` a few times to raise `net_inflow`.
3. **Class 2 — High Risk / Bottleneck (~150+ rows):**
   - Move `pot_density` to `3.6–4.9 p/m²`, raise `pot_noise` to `78–89 dB`, bump `dht1` temp (`34–38 °C`) and slight vibration on `imu1` (`0.2–0.5 g`).
4. **Class 3 — Critical / Stampede Surge (~150+ rows):**
   - Push `pot_density` above `5.0 p/m²` (and occasionally slide it up fast to create real `density_rate` surges!), raise `pot_noise` > `90 dB`, shake `imu1` (`> 0.6 g`).

Watch the **4 green/yellow/orange/red progress bars** on the dashboard fill up as you test each scenario!
