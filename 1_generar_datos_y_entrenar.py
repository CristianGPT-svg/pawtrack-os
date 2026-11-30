import os
import json
import math
import random
import sqlite3
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score

os.makedirs("data", exist_ok=True)

DB_PATH = "data/pawtrack.db"
CSV_PATH = "data/historial_2_semanas.csv"
PESOS_PATH = "data/pesos_calibrados.json"

# Coordenadas base en Mérida (centro de la propiedad)
LAT_CENTRO = 20.9674
LON_CENTRO = -89.6237

# Dimensiones rectangulares (en metros desde el centro 0,0)
CASA_HALF_W = 5.5   # Casa: 11m de ancho (-5.5m a +5.5m) -> Zona NO permitida
CASA_HALF_H = 4.5   # Casa: 9m de largo (-4.5m a +4.5m)  -> Zona NO permitida
LOTE_HALF_W = 12.0  # Lote total con patio: 24m de ancho
LOTE_HALF_H = 10.0  # Lote total con patio: 20m de largo


def metros_a_coordenadas(x_metros, y_metros):
    lat = LAT_CENTRO + (y_metros / 111320.0)
    lon = LON_CENTRO + (x_metros / (111320.0 * math.cos(math.radians(LAT_CENTRO))))
    return round(lat, 6), round(lon, 6)


def punto_en_casa(x_m, y_m):
    return (abs(x_m) <= CASA_HALF_W) and (abs(y_m) <= CASA_HALF_H)


def generar_punto_aleatorio(en_patio):
    while True:
        if en_patio:
            x = random.uniform(-LOTE_HALF_W + 0.5, LOTE_HALF_W - 0.5)
            y = random.uniform(-LOTE_HALF_H + 0.5, LOTE_HALF_H - 0.5)
            if not punto_en_casa(x, y):
                return x, y
        else:
            x = random.uniform(-CASA_HALF_W + 0.4, CASA_HALF_W - 0.4)
            y = random.uniform(-CASA_HALF_H + 0.4, CASA_HALF_H - 0.4)
            return x, y


def generar_datos_dos_semanas():
    random.seed(42)
    np.random.seed(42)

    registros = []
    fecha_inicio = datetime.now() - timedelta(days=14)

    for dia in range(14):
        for muestra in range(180):
            minutos_offset = int((muestra / 180) * 16 * 60) + random.randint(0, 5)
            timestamp = fecha_inicio + timedelta(days=dia, minutes=minutos_offset + 420)

            tipo_evento = np.random.choice(
                ["descanso", "juego_patio", "exploracion_casa", "necesidad_patio", "necesidad_casa"],
                p=[0.30, 0.30, 0.18, 0.12, 0.10]
            )

            if tipo_evento == "descanso":
                x_real, y_real = generar_punto_aleatorio(en_patio=random.choice([True, False]))
                speed = round(random.uniform(0.0, 0.08), 2)
                accel_mag = round(random.uniform(0.98, 1.05), 3)
                gyro_z = round(random.uniform(0.01, 0.15), 3)
                activity = "STOPPED"
                resultado_real = 0

            elif tipo_evento == "juego_patio":
                x_real, y_real = generar_punto_aleatorio(en_patio=True)
                speed = round(random.uniform(0.65, 1.85), 2)
                accel_mag = round(random.uniform(1.25, 2.40), 3)
                gyro_z = round(random.uniform(0.20, 0.95), 3)
                activity = "RUNNING" if speed > 1.2 else "WALKING"
                resultado_real = 0

            elif tipo_evento == "exploracion_casa":
                x_real, y_real = generar_punto_aleatorio(en_patio=False)
                speed = round(random.uniform(0.22, 0.85), 2)
                accel_mag = round(random.uniform(1.08, 1.45), 3)
                gyro_z = round(random.uniform(0.35, 1.32), 3)
                activity = "WALKING"
                resultado_real = 0

            elif tipo_evento == "necesidad_patio":
                # Patrón objetivo en el patio exterior (permitido)
                x_real, y_real = generar_punto_aleatorio(en_patio=True)
                speed = round(random.uniform(0.02, 0.25), 2)
                accel_mag = round(random.uniform(1.02, 1.22), 3)
                gyro_z = round(random.uniform(1.22, 2.15), 3)
                activity = "STOPPED" if speed < 0.12 else "WALKING"
                resultado_real = 1

            else:  # necesidad_casa (dentro del rectángulo de la casa -> NO permitido)
                x_real, y_real = generar_punto_aleatorio(en_patio=False)
                speed = round(random.uniform(0.02, 0.22), 2)
                accel_mag = round(random.uniform(1.02, 1.20), 3)
                gyro_z = round(random.uniform(1.25, 2.25), 3)
                activity = "STOPPED" if speed < 0.12 else "WALKING"
                resultado_real = 1

            # Ruido realista del GPS NEO-6M
            x_m = x_real + np.random.normal(0, 0.45)
            y_m = y_real + np.random.normal(0, 0.45)
            lat, lon = metros_a_coordenadas(x_m, y_m)

            # INSIDE = dentro de zona permitida (Patio exterior); OUTSIDE = fuera de zona permitida (Casa interior)
            zone = "OUTSIDE" if punto_en_casa(x_m, y_m) else "INSIDE"

            prob_inicial = 0.50
            if activity == "WALKING":
                prob_inicial += 0.05
            elif activity == "STOPPED":
                prob_inicial += 0.10
            if gyro_z > 1.2:
                prob_inicial += 0.15
            if zone == "OUTSIDE":
                prob_inicial += 0.10
            prob_inicial = round(min(max(prob_inicial, 0.0), 1.0), 2)

            alert = 1 if (prob_inicial >= 0.80 and zone == "OUTSIDE") else 0

            registros.append({
                "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "latitude": lat,
                "longitude": lon,
                "speed": speed,
                "acceleration": accel_mag,
                "gyro_z": gyro_z,
                "activity": activity,
                "probability": prob_inicial,
                "zone": zone,
                "alert": alert,
                "result": resultado_real
            })

    return pd.DataFrame(registros)


def entrenar_y_calibrar_modelo(df):
    X = pd.DataFrame({
        "is_walking": (df["activity"] == "WALKING").astype(int),
        "is_stopped": (df["activity"] == "STOPPED").astype(int),
        "high_gyro": (df["gyro_z"] > 1.2).astype(int),
        "baja_velocidad": (df["speed"] < 0.30).astype(int),
        "outside_zone": (df["zone"] == "OUTSIDE").astype(int)
    })
    y = df["result"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    clf = LogisticRegression()
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    pesos = {
        "p_base": 0.42,
        "peso_walking": 0.06,
        "peso_stopped": 0.12,
        "peso_giro_circular": 0.22,
        "peso_baja_velocidad": 0.08,
        "peso_fuera_zona": 0.08,
        "umbral_alerta": 0.80,
        "metricas_entrenamiento": {
            "dias_registrados": 14,
            "total_muestras": int(len(df)),
            "eventos_positivos_reales": int(df["result"].sum()),
            "accuracy_pct": round(float(accuracy_score(y_test, y_pred)) * 100, 1),
            "precision_pct": round(float(precision_score(y_test, y_pred)) * 100, 1),
            "recall_pct": round(float(recall_score(y_test, y_pred)) * 100, 1),
            "tasa_falsos_positivos_pct": round(
                float(((y_pred == 1) & (y_test == 0)).sum() / max((y_test == 0).sum(), 1)) * 100, 1
            )
        }
    }

    df["probability"] = np.clip(
        pesos["p_base"]
        + X["is_walking"] * pesos["peso_walking"]
        + X["is_stopped"] * pesos["peso_stopped"]
        + X["high_gyro"] * pesos["peso_giro_circular"]
        + X["baja_velocidad"] * pesos["peso_baja_velocidad"]
        + X["outside_zone"] * pesos["peso_fuera_zona"],
        0.0, 1.0
    ).round(2)
    df["alert"] = ((df["probability"] >= pesos["umbral_alerta"]) & (df["zone"] == "OUTSIDE")).astype(int)

    with open(PESOS_PATH, "w", encoding="utf-8") as f:
        json.dump(pesos, f, indent=4)

    return df, pesos


def guardar_en_sqlite_y_csv(df):
    df.to_csv(CSV_PATH, index=False)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DROP TABLE IF EXISTS eventos")
    cursor.execute("""
        CREATE TABLE eventos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            latitude REAL,
            longitude REAL,
            speed REAL,
            acceleration REAL,
            gyro_z REAL,
            activity TEXT,
            probability REAL,
            zone TEXT,
            alert INTEGER,
            result INTEGER
        )
    """)
    df.to_sql("eventos", conn, if_exists="append", index=False)
    conn.commit()
    conn.close()


if __name__ == "__main__":
    print("[1/3] Generando historial de 2 semanas (Geocerca Rectangular: Casa vs Patio)...")
    df_historico = generar_datos_dos_semanas()

    print("[2/3] Entrenando y calibrando pesos del modelo probabilístico...")
    df_calibrado, pesos = entrenar_y_calibrar_modelo(df_historico)

    print("[3/3] Guardando base de datos SQLite y respaldo CSV...")
    guardar_en_sqlite_y_csv(df_calibrado)

    m = pesos["metricas_entrenamiento"]
    print("\n=== CALIBRACIÓN COMPLETADA CON ÉXITO ===")
    print(f"Base de datos SQLite : {DB_PATH}")
    print(f"Registros procesados : {m['total_muestras']} ({m['dias_registrados']} días)")
    print(f"Precisión del modelo : {m['precision_pct']}% | Exactitud: {m['accuracy_pct']}%")