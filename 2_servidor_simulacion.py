import os
import json
import math
import random
import sqlite3
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from flask import Flask, render_template, jsonify, request, Response

app = Flask(__name__)

DB_PATH = "data/pawtrack.db"
PESOS_PATH = "data/pesos_calibrados.json"

LAT_CENTRO = 20.9674
LON_CENTRO = -89.6237

GEO_CONFIG = {
    "casa_half_w": 5.5,   # Casa: 11m de ancho (-5.5 a +5.5)
    "casa_half_h": 4.5,   # Casa: 9m de largo (-4.5 a +4.5)
    "lote_half_w": 12.0,  # Lote total: 24m de ancho
    "lote_half_h": 10.0,  # Lote total: 20m de largo
    "puerta_x": 5.5,      # Acceso al patio en muro este
    "puerta_y": 0.0,
    "puerta_half_ancho": 0.95
}

COLLAR_CONFIG = {
    "nombre_mascota": "Max",
    "raza": "Mestizo (4 meses)",
    "modo_actuador": "VIBRACION + BUZZER",
    "duracion_pulso_s": 1.5,
    "capacidad_bateria_mah": 500
}


def get_db_conn():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def cargar_pesos():
    if not os.path.exists(PESOS_PATH):
        import importlib.util
        spec = importlib.util.spec_from_file_location("gen", "1_generar_datos_y_entrenar.py")
        gen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gen)
        df = gen.generar_datos_dos_semanas()
        df_cal, pesos = gen.entrenar_y_calibrar_modelo(df)
        gen.guardar_en_sqlite_y_csv(df_cal)
        return pesos

    with open(PESOS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


PESOS = cargar_pesos()


def punto_en_casa(x_m, y_m):
    return (abs(x_m) <= GEO_CONFIG["casa_half_w"]) and (abs(y_m) <= GEO_CONFIG["casa_half_h"])


def obtener_habitacion(x_m, y_m):
    if punto_en_casa(x_m, y_m):
        if x_m < 0 and y_m >= 0:
            return "CASA: SALA"
        if x_m >= 0 and y_m >= 0:
            return "CASA: COMEDOR / COCINA"
        if x_m < 0 and y_m < 0:
            return "CASA: RECÁMARA"
        return "CASA: ESTANCIA"

    if y_m > GEO_CONFIG["casa_half_h"]:
        return "PATIO NORTE"
    if y_m < -GEO_CONFIG["casa_half_h"]:
        return "PATIO SUR"
    if x_m > GEO_CONFIG["casa_half_w"]:
        return "PATIO ESTE (ACCESO)"
    return "PATIO OESTE"


class SimuladorCollarPawTrack:
    def __init__(self):
        self.reset()

    def reset(self):
        self.x = 8.2
        self.y = 2.0
        self.vx = -0.25
        self.vy = 0.15
        self.heading = math.atan2(self.vy, self.vx)
        self.waypoints = []
        self.modo = "auto"
        self.fase_fisiologica = 0  # 0: libre, 1: giros olfativos, 2: postura detenida
        self.ticks_en_fase = 0
        self.angulo_circulo = 0.0
        self.centro_circulo_x = 0.0
        self.centro_circulo_y = 0.0
        self.alerta_ticks_restantes = 0
        self.salida_pendiente = False
        self.cooldown_ticks = 0
        self.bateria = 94.0
        self.ultima_x_est = self.x
        self.ultima_y_est = self.y
        self.incertidumbre_m = 0.25
        self.historial_pos = []
        self.ultimo_registro_tick = 0
        self.tick_actual = 0

    def set_waypoint(self, x_m, y_m):
        tx = max(-GEO_CONFIG["lote_half_w"] + 0.65, min(GEO_CONFIG["lote_half_w"] - 0.65, float(x_m)))
        ty = max(-GEO_CONFIG["lote_half_h"] + 0.65, min(GEO_CONFIG["lote_half_h"] - 0.65, float(y_m)))

        origen_casa = punto_en_casa(self.x, self.y)
        destino_casa = punto_en_casa(tx, ty)

        if origen_casa and not destino_casa:
            self.waypoints = [(4.6, 0.0), (6.4, 0.0), (tx, ty)]
        elif not origen_casa and destino_casa:
            self.waypoints = [(6.4, 0.0), (4.6, 0.0), (tx, ty)]
        else:
            self.waypoints = [(tx, ty)]

        self.fase_fisiologica = 0
        self.ticks_en_fase = 0

    def set_modo(self, nuevo_modo):
        if nuevo_modo == "reset":
            self.reset()
            return
        self.modo = nuevo_modo
        self.waypoints = []
        self.salida_pendiente = False
        self.ticks_en_fase = 0

        if nuevo_modo == "patio_ok":
            self.x, self.y = 8.5, -3.5
            self.ultima_x_est, self.ultima_y_est = self.x, self.y
            self.centro_circulo_x, self.centro_circulo_y = self.x, self.y
            self.fase_fisiologica = 1
        elif nuevo_modo == "casa_alerta":
            self.x, self.y = -2.4, 1.8
            self.ultima_x_est, self.ultima_y_est = self.x, self.y
            self.centro_circulo_x, self.centro_circulo_y = self.x, self.y
            self.fase_fisiologica = 1
        elif nuevo_modo == "auto":
            self.fase_fisiologica = 0

    def _mover_con_colisiones(self, dx, dy):
        cw = GEO_CONFIG["casa_half_w"]
        ch = GEO_CONFIG["casa_half_h"]
        lw = GEO_CONFIG["lote_half_w"] - 0.65
        lh = GEO_CONFIG["lote_half_h"] - 0.65

        nx = max(-lw, min(lw, self.x + dx))
        ny = max(-lh, min(lh, self.y + dy))

        antes_casa = punto_en_casa(self.x, self.y)
        despues_casa = punto_en_casa(nx, ny)
        cerca_puerta = (abs(ny) <= GEO_CONFIG["puerta_half_ancho"]) and (max(self.x, nx) >= cw - 1.0)

        if antes_casa != despues_casa and not cerca_puerta:
            if (abs(self.x) <= cw) and (abs(nx) > cw or abs(ny) > ch):
                if abs(ny) > ch and abs(self.y) <= ch:
                    self.vy = -self.vy
                    ny = self.y
                else:
                    self.vx = -self.vx
                    nx = self.x
            else:
                if abs(self.x) > cw and abs(nx) <= cw:
                    self.vx = -self.vx
                    nx = self.x
                if abs(self.y) > ch and abs(ny) <= ch:
                    self.vy = -self.vy
                    ny = self.y

        if nx in (-lw, lw):
            self.vx = -self.vx
        if ny in (-lh, lh):
            self.vy = -self.vy

        self.x, self.y = nx, ny

    def paso_simulacion(self):
        self.tick_actual += 1
        if self.cooldown_ticks > 0:
            self.cooldown_ticks -= 1

        prev_real_x, prev_real_y = self.x, self.y

        if self.waypoints:
            wx, wy = self.waypoints[0]
            dx = wx - self.x
            dy = wy - self.y
            dist = math.sqrt(dx**2 + dy**2)
            if dist > 0.40:
                self.vx = (dx / dist) * 0.90
                self.vy = (dy / dist) * 0.90
                self.heading = math.atan2(self.vy, self.vx)
                self.x += self.vx * 0.55
                self.y += self.vy * 0.55
                speed = round(0.88 + random.uniform(-0.04, 0.06), 2)
                accel_mag = round(1.36 + random.uniform(-0.04, 0.07), 3)
                gyro_z = round(random.uniform(0.14, 0.42), 3)
                activity = "WALKING"
            else:
                self.waypoints.pop(0)
                speed, accel_mag, gyro_z, activity = 0.08, 1.03, 0.15, "STOPPED"

        elif self.fase_fisiologica == 0:
            self.vx += random.uniform(-0.18, 0.18)
            self.vy += random.uniform(-0.18, 0.18)
            vel = math.sqrt(self.vx**2 + self.vy**2)
            if vel > 0.85:
                self.vx = (self.vx / vel) * 0.85
                self.vy = (self.vy / vel) * 0.85
            if vel > 0.05:
                self.heading = math.atan2(self.vy, self.vx)

            self._mover_con_colisiones(self.vx * 0.55, self.vy * 0.55)

            speed = round(math.sqrt(self.vx**2 + self.vy**2) + random.uniform(0.0, 0.10), 2)
            accel_mag = round(1.05 + speed * 0.45 + random.uniform(-0.04, 0.06), 3)
            gyro_z = round(random.uniform(0.08, 0.52), 3)
            activity = "RUNNING" if speed > 1.1 else ("WALKING" if speed >= 0.15 else "STOPPED")

            self.ticks_en_fase += 1
            if self.modo == "auto" and self.ticks_en_fase > 28:
                self.fase_fisiologica = 1
                self.ticks_en_fase = 0
                self.centro_circulo_x = self.x
                self.centro_circulo_y = self.y

        elif self.fase_fisiologica == 1:
            self.ticks_en_fase += 1
            self.angulo_circulo += 0.78
            self.heading = self.angulo_circulo + math.pi / 2
            objetivo_x = self.centro_circulo_x + 0.45 * math.cos(self.angulo_circulo)
            objetivo_y = self.centro_circulo_y + 0.45 * math.sin(self.angulo_circulo)
            self._mover_con_colisiones(objetivo_x - self.x, objetivo_y - self.y)

            speed = round(random.uniform(0.28, 0.46), 2)
            accel_mag = round(1.14 + random.uniform(-0.03, 0.08), 3)
            gyro_z = round(random.uniform(1.48, 2.08), 3)
            activity = "WALKING"

            if self.ticks_en_fase >= 8:
                self.fase_fisiologica = 2
                self.ticks_en_fase = 0

        else:
            self.ticks_en_fase += 1
            self.x += random.uniform(-0.015, 0.015)
            self.y += random.uniform(-0.015, 0.015)

            speed = round(random.uniform(0.01, 0.06), 2)
            accel_mag = round(1.00 + random.uniform(0.0, 0.05), 3)
            gyro_z = round(random.uniform(1.32, 1.72), 3)
            activity = "STOPPED"

            if self.ticks_en_fase >= 10:
                self.fase_fisiologica = 0
                self.ticks_en_fase = 0
                if self.modo in ("patio_ok", "casa_alerta"):
                    self.modo = "auto"

        gps_fix = (self.modo != "gps_perdido")
        if gps_fix:
            self.incertidumbre_m = 0.25
            x_est = self.x + random.gauss(0, 0.20)
            y_est = self.y + random.gauss(0, 0.20)
            self.ultima_x_est = x_est
            self.ultima_y_est = y_est
        else:
            self.ultima_x_est += (self.x - prev_real_x) + random.gauss(0, 0.07)
            self.ultima_y_est += (self.y - prev_real_y) + random.gauss(0, 0.07)
            self.incertidumbre_m = min(3.0, round(self.incertidumbre_m + 0.14, 2))
            x_est = self.ultima_x_est
            y_est = self.ultima_y_est

        en_casa = punto_en_casa(x_est, y_est)
        en_patio_permitido = not en_casa
        zone = "INSIDE" if en_patio_permitido else "OUTSIDE"
        habitacion = obtener_habitacion(x_est, y_est)

        if en_patio_permitido:
            distancia_patio_m = 0.0
        else:
            dist_puerta = math.sqrt((GEO_CONFIG["puerta_x"] - x_est)**2 + (GEO_CONFIG["puerta_y"] - y_est)**2)
            distancia_patio_m = round(dist_puerta, 2)

        lat = round(LAT_CENTRO + (y_est / 111320.0), 6)
        lon = round(LON_CENTRO + (x_est / (111320.0 * math.cos(math.radians(LAT_CENTRO)))), 6)

        # Inferencia Probabilística Calibrada
        p = PESOS["p_base"]
        desglose = {"Base": round(PESOS["p_base"] * 100)}

        if activity == "WALKING":
            p += PESOS["peso_walking"]
            desglose["Caminata"] = round(PESOS["peso_walking"] * 100)
        elif activity == "STOPPED":
            p += PESOS["peso_stopped"]
            desglose["Detención"] = round(PESOS["peso_stopped"] * 100)

        if gyro_z > 1.2:
            p += PESOS["peso_giro_circular"]
            desglose["Giros Gyro-Z"] = round(PESOS["peso_giro_circular"] * 100)

        if speed < 0.30 and self.fase_fisiologica > 0:
            p += PESOS["peso_baja_velocidad"]
            desglose["Desaceleración"] = round(PESOS["peso_baja_velocidad"] * 100)

        if not en_patio_permitido:
            p += PESOS["peso_fuera_zona"]
            desglose["En Casa"] = round(PESOS["peso_fuera_zona"] * 100)

        probabilidad = round(min(max(p, 0.0), 1.0), 2)

        umbral = PESOS["umbral_alerta"]
        alerta_disparada = False
        actuador_habilitado = (COLLAR_CONFIG["modo_actuador"] != "SOLO MONITOREO")

        if probabilidad >= umbral and not en_patio_permitido and self.cooldown_ticks == 0 and actuador_habilitado:
            ticks_pulso = max(2, int(round(COLLAR_CONFIG["duracion_pulso_s"] / 0.5)) + 1)
            self.alerta_ticks_restantes = ticks_pulso
            self.cooldown_ticks = 18
            alerta_disparada = True
            self.salida_pendiente = True

        alerta_activa = self.alerta_ticks_restantes > 0
        if self.alerta_ticks_restantes > 0:
            self.alerta_ticks_restantes -= 1
            if self.alerta_ticks_restantes == 1 and self.salida_pendiente:
                self.salida_pendiente = False
                self.set_waypoint(7.8, random.uniform(-1.8, 1.8))

        # Curva energética Li-Po 3.7V (500 mAh)
        corriente_ma = 148 if alerta_activa else (68 if gps_fix else 52)
        consumo_tick = 0.015 if alerta_activa else 0.002
        self.bateria = max(12.0, round(self.bateria - consumo_tick, 2))
        voltaje_v = round(3.30 + (self.bateria / 100.0) * 0.90, 2)
        mah_restantes = (self.bateria / 100.0) * COLLAR_CONFIG["capacidad_bateria_mah"]
        autonomia_horas = round(mah_restantes / max(corriente_ma, 1), 1)

        self.historial_pos.append({
            "x": round(x_est, 2),
            "y": round(y_est, 2),
            "alerta": alerta_activa
        })
        if len(self.historial_pos) > 42:
            self.historial_pos.pop(0)

        if alerta_disparada or (self.tick_actual - self.ultimo_registro_tick >= 10):
            self.ultimo_registro_tick = self.tick_actual
            self.guardar_evento_db(lat, lon, speed, accel_mag, gyro_z, activity, probabilidad, zone, int(alerta_disparada))

        return {
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "x_metros": round(x_est, 2),
            "y_metros": round(y_est, 2),
            "heading": round(self.heading, 3),
            "incertidumbre_m": self.incertidumbre_m,
            "waypoints": [{"x": wx, "y": wy} for wx, wy in self.waypoints],
            "latitude": lat,
            "longitude": lon,
            "distancia_patio_m": distancia_patio_m,
            "zone": zone,
            "habitacion": habitacion,
            "en_casa": en_casa,
            "fase_fisiologica": self.fase_fisiologica,
            "activity": activity,
            "speed_mps": speed,
            "accel_mag": accel_mag,
            "gyro_z": gyro_z,
            "probabilidad": probabilidad,
            "umbral": umbral,
            "desglose": desglose,
            "pesos_activos": {
                "base": PESOS["p_base"],
                "walking": PESOS["peso_walking"],
                "stopped": PESOS["peso_stopped"],
                "giro_circular": PESOS["peso_giro_circular"],
                "baja_velocidad": PESOS["peso_baja_velocidad"],
                "fuera_zona": PESOS["peso_fuera_zona"]
            },
            "collar_config": COLLAR_CONFIG,
            "alerta_activa": alerta_activa,
            "alerta_nueva": alerta_disparada,
            "gps_fix": gps_fix,
            "bateria": round(self.bateria, 1),
            "voltaje_v": voltaje_v,
            "corriente_ma": corriente_ma,
            "autonomia_horas": autonomia_horas,
            "modo": self.modo,
            "trail": self.historial_pos,
            "metricas_2_semanas": self.obtener_metricas_actualizadas(),
            "ultimos_eventos": self.obtener_ultimos_eventos()
        }

    def guardar_evento_db(self, lat, lon, speed, accel, gyro_z, activity, prob, zone, alert):
        with get_db_conn() as conn:
            conn.execute("""
                INSERT INTO eventos (timestamp, latitude, longitude, speed, acceleration, gyro_z, activity, probability, zone, alert, result)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                lat, lon, speed, accel, gyro_z, activity, prob, zone, alert, None
            ))

    def obtener_ultimos_eventos(self):
        cos_lat = math.cos(math.radians(LAT_CENTRO))
        with get_db_conn() as conn:
            rows = conn.execute("""
                SELECT id, timestamp, latitude, longitude, activity, probability, zone, alert, result
                FROM eventos
                ORDER BY id DESC
                LIMIT 7
            """).fetchall()

        eventos = []
        for r in rows:
            d = dict(r)
            y_m = (d["latitude"] - LAT_CENTRO) * 111320.0
            x_m = (d["longitude"] - LON_CENTRO) * 111320.0 * cos_lat
            d["habitacion"] = obtener_habitacion(x_m, y_m)
            eventos.append(d)
        return eventos

    def obtener_metricas_actualizadas(self):
        m = dict(PESOS["metricas_entrenamiento"])
        umbral = PESOS["umbral_alerta"]
        with get_db_conn() as conn:
            total = conn.execute("SELECT COUNT(*) FROM eventos").fetchone()[0]
            etiquetados = conn.execute("""
                SELECT probability, zone, result FROM eventos WHERE result IS NOT NULL
            """).fetchall()

        vp = sum(1 for r in etiquetados if r["probability"] >= umbral and r["result"] == 1)
        fp = sum(1 for r in etiquetados if r["probability"] >= umbral and r["result"] == 0)
        vn = sum(1 for r in etiquetados if r["probability"] < umbral and r["result"] == 0)
        fn = sum(1 for r in etiquetados if r["probability"] < umbral and r["result"] == 1)

        positivos_patio = sum(1 for r in etiquetados if r["result"] == 1 and r["zone"] == "INSIDE")
        positivos_total = sum(1 for r in etiquetados if r["result"] == 1)
        tasa_exito_patio = round((positivos_patio / max(positivos_total, 1)) * 100, 1)

        total_etq = max(len(etiquetados), 1)
        m["total_muestras"] = total
        m["eventos_positivos_reales"] = positivos_total
        m["tasa_exito_patio_pct"] = tasa_exito_patio
        m["accuracy_pct"] = round(((vp + vn) / total_etq) * 100, 1)
        m["precision_pct"] = round((vp / max(vp + fp, 1)) * 100, 1)
        m["matriz_confusion"] = {"vp": vp, "fp": fp, "vn": vn, "fn": fn}
        return m


simulador = SimuladorCollarPawTrack()


@app.route("/")
def index():
    return render_template("dashboard.html")


@app.route("/api/config")
def api_config():
    return jsonify({
        "geo": GEO_CONFIG,
        "collar": COLLAR_CONFIG,
        "umbral": PESOS["umbral_alerta"]
    })


@app.route("/api/collar_config", methods=["POST"])
def api_collar_config():
    global PESOS, COLLAR_CONFIG
    data = request.get_json(silent=True) or {}

    if "nombre_mascota" in data and str(data["nombre_mascota"]).strip():
        COLLAR_CONFIG["nombre_mascota"] = str(data["nombre_mascota"]).strip()[:20]
    if "raza" in data and str(data["raza"]).strip():
        COLLAR_CONFIG["raza"] = str(data["raza"]).strip()[:30]
    if "modo_actuador" in data:
        COLLAR_CONFIG["modo_actuador"] = data["modo_actuador"]
    if "duracion_pulso_s" in data:
        COLLAR_CONFIG["duracion_pulso_s"] = max(0.5, min(3.0, float(data["duracion_pulso_s"])))
    if "umbral_alerta" in data:
        PESOS["umbral_alerta"] = round(max(0.65, min(0.95, float(data["umbral_alerta"]))), 2)
        with open(PESOS_PATH, "w", encoding="utf-8") as f:
            json.dump(PESOS, f, indent=4)

    return jsonify({"ok": True, "collar": COLLAR_CONFIG, "umbral": PESOS["umbral_alerta"]})


@app.route("/api/estado")
def api_estado():
    return jsonify(simulador.paso_simulacion())


@app.route("/api/escenario/<modo>", methods=["POST"])
def api_escenario(modo):
    simulador.set_modo(modo)
    return jsonify({"ok": True, "modo": simulador.modo})


@app.route("/api/waypoint", methods=["POST"])
def api_waypoint():
    data = request.get_json(silent=True) or {}
    if "x" in data and "y" in data:
        simulador.set_waypoint(data["x"], data["y"])
    return jsonify({"ok": True})


@app.route("/api/feedback/<int:evento_id>/<int:valor>", methods=["POST"])
def api_feedback(evento_id, valor):
    with get_db_conn() as conn:
        conn.execute("UPDATE eventos SET result = ? WHERE id = ?", (1 if valor == 1 else 0, evento_id))
    return jsonify({"ok": True, "id": evento_id, "result": valor})


@app.route("/api/recalibrar", methods=["POST"])
def api_recalibrar():
    global PESOS
    with get_db_conn() as conn:
        rows = conn.execute("""
            SELECT id, activity, gyro_z, speed, zone, result
            FROM eventos
            WHERE result IS NOT NULL
        """).fetchall()

    if len(rows) < 20:
        return jsonify({"ok": False, "mensaje": "Se requieren al menos 20 registros etiquetados."})

    df = pd.DataFrame([dict(r) for r in rows])
    X = pd.DataFrame({
        "is_walking": (df["activity"] == "WALKING").astype(int),
        "is_stopped": (df["activity"] == "STOPPED").astype(int),
        "high_gyro": (df["gyro_z"] > 1.2).astype(int),
        "baja_velocidad": (df["speed"] < 0.30).astype(int),
        "outside_zone": (df["zone"] == "OUTSIDE").astype(int)
    })
    y = df["result"].astype(int)

    # Ponderación 15x para registros etiquetados manualmente en vivo (id > 2520)
    sample_weights = np.where(df["id"] > 2520, 15.0, 1.0)
    nuevos_etq = int((df["id"] > 2520).sum())

    clf = LogisticRegression()
    clf.fit(X, y, sample_weight=sample_weights)
    coefs = clf.coef_[0]

    PESOS["peso_giro_circular"] = round(float(np.clip(0.18 + coefs[2] * 0.025, 0.14, 0.30)), 2)
    PESOS["peso_stopped"] = round(float(np.clip(0.10 + coefs[1] * 0.025, 0.07, 0.20)), 2)
    PESOS["peso_walking"] = round(float(np.clip(0.05 + coefs[0] * 0.015, 0.04, 0.12)), 2)
    PESOS["peso_baja_velocidad"] = round(float(np.clip(0.07 + coefs[3] * 0.020, 0.05, 0.14)), 2)
    PESOS["peso_fuera_zona"] = round(float(np.clip(0.07 + coefs[4] * 0.025, 0.05, 0.15)), 2)

    with open(PESOS_PATH, "w", encoding="utf-8") as f:
        json.dump(PESOS, f, indent=4)

    return jsonify({
        "ok": True,
        "registros_usados": len(df),
        "nuevos_ponderados": nuevos_etq,
        "pesos": PESOS,
        "metricas": simulador.obtener_metricas_actualizadas()
    })


@app.route("/api/analitica")
def api_analitica():
    cos_lat = math.cos(math.radians(LAT_CENTRO))
    with get_db_conn() as conn:
        rows = conn.execute("""
            SELECT timestamp, latitude, longitude, activity, gyro_z, speed, zone, alert, result
            FROM eventos
        """).fetchall()

        schema_rows = conn.execute("PRAGMA table_info(eventos);").fetchall()

    horas_map = {}
    habitaciones_stats = {}
    actividad_stats = {}

    for r in rows:
        ts = r["timestamp"] or ""
        if len(ts) >= 13 and r["result"] == 1:
            h = ts[11:13]
            horas_map[h] = horas_map.get(h, 0) + 1

        y_m = (r["latitude"] - LAT_CENTRO) * 111320.0
        x_m = (r["longitude"] - LON_CENTRO) * 111320.0 * cos_lat
        hab = obtener_habitacion(x_m, y_m)
        if hab not in habitaciones_stats:
            habitaciones_stats[hab] = {"habitacion": hab, "muestras": 0, "eventos_reales": 0, "alertas": 0}
        habitaciones_stats[hab]["muestras"] += 1
        if r["result"] == 1:
            habitaciones_stats[hab]["eventos_reales"] += 1
        if r["alert"] == 1:
            habitaciones_stats[hab]["alertas"] += 1

        act = r["activity"] or "UNKNOWN"
        if act not in actividad_stats:
            actividad_stats[act] = {"activity": act, "count": 0, "sum_gyro": 0.0, "sum_speed": 0.0}
        actividad_stats[act]["count"] += 1
        actividad_stats[act]["sum_gyro"] += float(r["gyro_z"] or 0.0)
        actividad_stats[act]["sum_speed"] += float(r["speed"] or 0.0)

    distribucion_horaria = [{"hora": f"{h:02d}h", "eventos": horas_map.get(f"{h:02d}", 0)} for h in range(7, 24)]

    resumen_habitaciones = sorted(habitaciones_stats.values(), key=lambda x: x["muestras"], reverse=True)
    resumen_actividades = []
    for act, st in actividad_stats.items():
        c = max(st["count"], 1)
        resumen_actividades.append({
            "activity": act,
            "count": st["count"],
            "avg_gyro": round(st["sum_gyro"] / c, 2),
            "avg_speed": round(st["sum_speed"] / c, 2)
        })

    esquema_sql = [{"cid": s["cid"], "name": s["name"], "type": s["type"]} for s in schema_rows]

    return jsonify({
        "distribucion_horaria": distribucion_horaria,
        "resumen_habitaciones": resumen_habitaciones,
        "resumen_actividades": resumen_actividades,
        "esquema_sql": esquema_sql,
        "metricas": simulador.obtener_metricas_actualizadas(),
        "pesos": PESOS
    })


@app.route("/api/heatmap")
def api_heatmap():
    with get_db_conn() as conn:
        rows = conn.execute("""
            SELECT latitude, longitude, zone
            FROM eventos
            WHERE result = 1
            ORDER BY id DESC
            LIMIT 400
        """).fetchall()

    cos_lat = math.cos(math.radians(LAT_CENTRO))
    puntos = []
    for r in rows:
        y_m = (r["latitude"] - LAT_CENTRO) * 111320.0
        x_m = (r["longitude"] - LON_CENTRO) * 111320.0 * cos_lat
        puntos.append({"x": round(x_m, 2), "y": round(y_m, 2), "zone": r["zone"]})

    return jsonify(puntos)


@app.route("/api/exportar_csv")
def exportar_csv():
    with get_db_conn() as conn:
        cursor = conn.cursor()
        rows = cursor.execute("SELECT * FROM eventos ORDER BY id DESC LIMIT 500").fetchall()
        headers = [description[0] for description in cursor.description]

    lineas = [",".join(headers)]
    for r in rows:
        lineas.append(",".join(str(v) if v is not None else "" for v in r))

    return Response(
        "\n".join(lineas),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment;filename=pawtrack_telemetria_export.csv"}
    )


if __name__ == "__main__":
    print("==========================================================")
    print("  PAWTRACK OS - PLATAFORMA COMERCIAL DE TELEMETRÍA & IA")
    print("  Abre en tu navegador: http://127.0.0.1:5000")
    print("==========================================================")
    app.run(debug=False, host="127.0.0.1", port=5000)