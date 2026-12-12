import os, json, math, pickle
from datetime import datetime, timezone, timedelta
import requests
import pandas as pd
 
# ======================================================================
# BLOQUE DE CONFIGURACIÓN (SOLO EDITA ESTA SECCIÓN — IGUAL QUE SESIÓN 4)
# ======================================================================
MODELO_ACTIVO = 'RF'           # Opciones: 'LINEAL', 'LOGISTICA', 'ARBOL', 'RF', 'KNN'
 
LAT, LON = -0.326112, -78.427029   # Coordenadas de TU casa
SECTOR   = 'El Colibri'       # Sector general (SIN dirección exacta)
 
# --- 1. Regresión Lineal (pega tus 4 coeficientes de Orange) ---
lin_int, lin_t, lin_h, lin_v = -4.78181, 0.132341, 0.0339001, 0.0584696
UMBRAL_MM = 0.24   # Si predice <= UMBRAL_MM dice 'No' y registra 0.0 mm
 
# --- 2. Regresión Logística (pega tus 4 coeficientes SIN Z-score) ---
log_int, log_t, log_h, log_v = -39.3418, 1.19805, 0.234982, 0.235774
 
# --- 3. Árbol de Decisión (pega TU función if/else de Gemini Pro) ---
def predecir_arbol(row):
    if row['temperature_2m'] <= 12.7:
        if row['temperature_2m'] <= 11.6:
            return 'No'
        else:  # temperature_2m > 11.6
            if row['wind_speed_10m'] <= 2.2:
                return 'No'
            else:  # wind_speed_10m > 2.2
                return 'No'
    else:  # temperature_2m > 12.7
        if row['wind_speed_10m'] <= 2.0:
            if row['temperature_2m'] <= 14.1:
                if row['relative_humidity_2m'] <= 93:
                    return 'No'
                else:  # relative_humidity_2m > 93
                    if row['wind_speed_10m'] <= 0.9:
                        return 'No'
                    else:  # wind_speed_10m > 0.9
                        return 'No'
            else:  # temperature_2m > 14.1
                if row['relative_humidity_2m'] <= 72:
                    return 'No'
                else:  # relative_humidity_2m > 72
                    if row['temperature_2m'] <= 15.1:
                        return 'No'
                    else:  # temperature_2m > 15.1
                        return 'Si'
        else:  # wind_speed_10m > 2.0
            if row['relative_humidity_2m'] <= 63:
                if row['wind_speed_10m'] <= 5.3:
                    if row['temperature_2m'] <= 20.7:
                        return 'No'
                    else:  # temperature_2m > 20.7
                        return 'No'
                else:  # wind_speed_10m > 5.3
                    if row['relative_humidity_2m'] <= 53:
                        return 'No'
                    else:  # relative_humidity_2m > 53
                        return 'Si'
            else:  # relative_humidity_2m > 63
                if row['temperature_2m'] <= 18.9:
                    if row['relative_humidity_2m'] <= 89:
                        return 'Si'
                    else:  # relative_humidity_2m > 89
                        return 'Si'
                else:  # temperature_2m > 18.9
                    return 'Si'

pas = df_pasado.copy()
pas['pred'] = pas.apply(predecir_arbol, axis=1)
acierto = (pas['pred'] == pas['real']).mean() * 100
fp = ((pas['pred'] == 'Si') & (pas['real'] == 'No')).sum()
fn = ((pas['pred'] == 'No') & (pas['real'] == 'Si')).sum()
print(f'ÁRBOL DE DECISIÓN (24h reales) -> Efectividad: {acierto:.1f}% | FP: {fp} | FN: {fn}')

fut = df_futuro.copy()
fut['pred_llueve'] = fut.apply(predecir_arbol, axis=1)
display(fut)

# Matriz de confusión en texto con totales (24h reales)
vn = ((pas['real'] == 'No') & (pas['pred'] == 'No')).sum()
vp = ((pas['real'] == 'Si') & (pas['pred'] == 'Si')).sum()
print('\n--- MATRIZ DE CONFUSIÓN (24h reales) ---')
print('                     PREDICCIÓN')
print('                  No     Si  | Total Real')
print('----------------+------------+-----------')
print(f'REAL  No        | {vn:2d}     {fp:2d}  |    {vn+fp:2d}')
print(f'      Si        | {fn:2d}     {vp:2d}  |    {fn+vp:2d}')
print('----------------+------------+-----------')
print(f'Total Pred      | {vn+fn:2d}     {fp+vp:2d}  |    {len(pas):2d}')
 
# --- 4 y 5. Random Forest y k-NN (rutas exactas en tu repo /models) ---
RUTA_RF_PKL  = 'Models/rf_desde_orange.pkl'
RUTA_KNN_PKL = 'Models/kNN_desde_orange.pkl'
INDICE_SI    = 1   # Verifica en Orange qué número es 'Si' (0 o 1)
# ======================================================================
 
# 1. Consultar Open-Meteo (últimas 24h reales + próximas 6h en hora Ecuador)
url = 'https://api.open-meteo.com/v1/forecast'
params = {
    'latitude': LAT, 'longitude': LON,
    'hourly': 'temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m',
    'past_days': 1, 'forecast_days': 2, 'timezone': 'America/Guayaquil'
}
df_api = pd.DataFrame(requests.get(url, params=params, timeout=20).json()['hourly'])
df_api['time_dt'] = pd.to_datetime(df_api['time'])
ahora = datetime.now(timezone(timedelta(hours=-5))).replace(tzinfo=None)
cols = ['temperature_2m', 'relative_humidity_2m', 'wind_speed_10m']
 
df_pasado = df_api[df_api['time_dt'] <= ahora].tail(24).copy()
df_pasado['real'] = df_pasado['precipitation'].apply(lambda x: 'Si' if x > 0 else 'No')
df_futuro = df_api[df_api['time_dt'] > ahora].head(6)[['time'] + cols].copy()

# --- REVISION SI EXISTE PREDICCION ---
if os.path.exists('data/historial_predicciones.csv'):
    h_prev = pd.read_csv('data/historial_predicciones.csv')['hora_objetivo'].values
    if df_futuro.iloc[0]['time'] in h_prev:
        print('Hora ya registrada. Omitiendo sin hacer commit.')
        raise SystemExit(0)

# 2. Ejecutar el modelo seleccionado en MODELO_ACTIVO (todos en unidades originales)
pas = df_pasado.copy()
fut = df_futuro.copy()
 
if MODELO_ACTIVO == 'LINEAL':
    NOMBRE_MODELO, TIPO_EXTRA = 'Regresión Lineal (Orange)', 'mm'
    def _fn(r):
        mm = lin_int + lin_t*r['temperature_2m'] + lin_h*r['relative_humidity_2m'] + lin_v*r['wind_speed_10m']
        return ('Si' if mm > UMBRAL_MM else 'No'), (0.0 if mm <= UMBRAL_MM else round(mm, 3))
    pas[['pred', 'valor_extra']] = pas.apply(lambda r: pd.Series(_fn(r)), axis=1)
    fut[['pred_llueve', 'valor_extra']] = fut.apply(lambda r: pd.Series(_fn(r)), axis=1)
 
elif MODELO_ACTIVO == 'LOGISTICA':
    NOMBRE_MODELO, TIPO_EXTRA = 'Regresión Logística (Orange)', 'prob_pct'
    def _fn(r):
        z = log_int + log_t*r['temperature_2m'] + log_h*r['relative_humidity_2m'] + log_v*r['wind_speed_10m']
        p = 1 / (1 + math.exp(-z))
        return ('Si' if p >= 0.5 else 'No'), round(p * 100, 1)
    pas[['pred', 'valor_extra']] = pas.apply(lambda r: pd.Series(_fn(r)), axis=1)
    fut[['pred_llueve', 'valor_extra']] = fut.apply(lambda r: pd.Series(_fn(r)), axis=1)
 
elif MODELO_ACTIVO == 'ARBOL':
    NOMBRE_MODELO, TIPO_EXTRA = 'Árbol de Decisión (Orange)', 'ninguno'
    pas['pred'], pas['valor_extra'] = pas.apply(predecir_arbol, axis=1), None
    fut['pred_llueve'], fut['valor_extra'] = fut.apply(predecir_arbol, axis=1), None
 
elif MODELO_ACTIVO == 'RF':
    NOMBRE_MODELO, TIPO_EXTRA = 'Random Forest (Orange .pkl)', 'prob_pct'
    with open(RUTA_RF_PKL, 'rb') as f: rf = pickle.load(f)
    Xp, Xf = pas[cols].values, fut[cols].values
    pas['pred'] = ['Si' if p == INDICE_SI else 'No' for p in rf.predict(Xp)]
    pas['valor_extra'] = (rf.predict_proba(Xp)[:, INDICE_SI] * 100).round(1)
    fut['pred_llueve'] = ['Si' if p == INDICE_SI else 'No' for p in rf.predict(Xf)]
    fut['valor_extra'] = (rf.predict_proba(Xf)[:, INDICE_SI] * 100).round(1)
 
elif MODELO_ACTIVO == 'KNN':
    NOMBRE_MODELO, TIPO_EXTRA = 'k-NN (Orange .pkl)', 'prob_pct'
    with open(RUTA_KNN_PKL, 'rb') as f: knn = pickle.load(f)
    Xp, Xf = pas[cols].values, fut[cols].values   # Directo SIN Z-score (igual que Orange)
    pas['pred'] = ['Si' if p == INDICE_SI else 'No' for p in knn.predict(Xp)]
    pas['valor_extra'] = (knn.predict_proba(Xp)[:, INDICE_SI] * 100).round(1)
    fut['pred_llueve'] = ['Si' if p == INDICE_SI else 'No' for p in knn.predict(Xf)]
    fut['valor_extra'] = (knn.predict_proba(Xf)[:, INDICE_SI] * 100).round(1)
else:
    raise ValueError(f'MODELO_ACTIVO no válido: {MODELO_ACTIVO}')
 
# 3. Auditoría de las últimas 24h (efectividad + matriz de confusión)
os.makedirs('data', exist_ok=True)
ef_24h = round((pas['pred'] == pas['real']).mean() * 100, 1)
vn = int(((pas['real'] == 'No') & (pas['pred'] == 'No')).sum())
fp = int(((pas['real'] == 'No') & (pas['pred'] == 'Si')).sum())
fn = int(((pas['real'] == 'Si') & (pas['pred'] == 'No')).sum())
vp = int(((pas['real'] == 'Si') & (pas['pred'] == 'Si')).sum())
 
aud_path = 'data/auditoria_24h.csv'
pd.DataFrame([{
    'fecha_ecuador': ahora.strftime('%Y-%m-%d %H:%M'),
    'modelo_codigo': MODELO_ACTIVO, 'modelo_nombre': NOMBRE_MODELO,
    'efectividad_24h_pct': ef_24h, 'vn': vn, 'fp': fp, 'fn': fn, 'vp': vp
}]).to_csv(aud_path, mode='a', header=not os.path.exists(aud_path), index=False)
 
# 4. Verificación hora a hora: cerrar predicciones pasadas + registrar la siguiente hora
hist_path = 'data/historial_predicciones.csv'
cols_hist = ['fecha_prediccion', 'hora_objetivo', 'modelo_codigo', 'modelo_nombre',
             'tipo_valor_extra', 'pred_llueve', 'valor_extra', 'mm_real', 'llovio_real', 'acerto']
df_hist = pd.read_csv(hist_path, dtype=object) if os.path.exists(hist_path) else pd.DataFrame(columns=cols_hist)
 
# 4a. Comparar horas pasadas pendientes contra la precipitación REAL recién llegada
mapa_real = df_pasado.set_index('time')['precipitation'].to_dict()
for i, fila in df_hist.iterrows():
    h_obj = fila['hora_objetivo']
    if (pd.isna(fila['llovio_real']) or str(fila['llovio_real']) == '') and h_obj in mapa_real:
        mm_r = round(float(mapa_real[h_obj]), 3)
        ll_r = 'Si' if mm_r > 0 else 'No'
        df_hist.at[i, 'mm_real'] = mm_r
        df_hist.at[i, 'llovio_real'] = ll_r
        df_hist.at[i, 'acerto'] = 1 if fila['pred_llueve'] == ll_r else 0
 
# 4b. Registrar la predicción de la siguiente hora (evitando duplicar si corres 2 veces la misma hora)
prox = fut.iloc[0]
nueva_fila = {
    'fecha_prediccion': ahora.strftime('%Y-%m-%d %H:%M'),
    'hora_objetivo': prox['time'], 'modelo_codigo': MODELO_ACTIVO,
    'modelo_nombre': NOMBRE_MODELO, 'tipo_valor_extra': TIPO_EXTRA,
    'pred_llueve': prox['pred_llueve'],
    'valor_extra': '' if pd.isna(prox['valor_extra']) else prox['valor_extra'],
    'mm_real': '', 'llovio_real': '', 'acerto': ''
}
df_hist = df_hist[df_hist['hora_objetivo'] != prox['time']]
df_hist = pd.concat([df_hist, pd.DataFrame([nueva_fila])], ignore_index=True)
df_hist.to_csv(hist_path, index=False)
 
# 5. Resumen acumulado en vivo y guardado de data/estado_clima.json para GitHub Pages
verif = df_hist[df_hist['acerto'].isin([0, 1, '0', '1', 0.0, 1.0])]
tot_v = int(len(verif))
aci_v = int(pd.to_numeric(verif['acerto']).sum()) if tot_v > 0 else 0
estado = {
    'actualizado_ecuador': ahora.strftime('%Y-%m-%d %H:%M'),
    'sector': SECTOR, 'modelo_codigo': MODELO_ACTIVO,
    'modelo_nombre': NOMBRE_MODELO, 'tipo_valor_extra': TIPO_EXTRA,
    'auditoria_24h': {'efectividad_pct': ef_24h, 'vn': vn, 'fp': fp, 'fn': fn, 'vp': vp},
    'resumen_vivo': {
        'horas_verificadas': tot_v, 'aciertos': aci_v, 'fallos': tot_v - aci_v,
        'efectividad_viva_pct': round((aci_v / tot_v) * 100, 1) if tot_v > 0 else None
    },
    'pronostico_6h': fut.where(pd.notnull(fut), None).to_dict(orient='records')
}
with open('data/estado_clima.json', 'w', encoding='utf-8') as f:
    json.dump(estado, f, ensure_ascii=False, indent=2)
 
print(f'OK [{NOMBRE_MODELO}] 24h: {ef_24h}% (VN:{vn} FP:{fp} FN:{fn} VP:{vp}) | Vivo: {aci_v}/{tot_v}')
