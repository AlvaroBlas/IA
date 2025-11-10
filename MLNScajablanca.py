import pandas as pd
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
# Usaremos ParameterGrid para definir la "fuerza bruta"
from sklearn.model_selection import ParameterGrid
import numpy as np
import warnings

# Ignorar warnings para un reporte más limpio
warnings.filterwarnings('ignore')

# --- 1. Cargar y Preparar Datos (Dataset de Salud de Kaggle) ---

data_url = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"

try:
    df = pd.read_csv(data_url)
except Exception as e:
    print(f"Error al cargar datos. {e}")
    exit()

# Convertir columnas de texto a números
df['sex'] = df['sex'].map({'male': 0, 'female': 1})
df['smoker'] = df['smoker'].map({'no': 0, 'yes': 1})

# Seleccionamos las 3 características clave de salud
features = ['bmi', 'smoker', 'charges']
X = df[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"Datos de Pacientes cargados y escalados. {X_scaled.shape[0]} muestras, {X_scaled.shape[1]} características.")
print("---" * 10)

# --- 3. MLNS – Caja Blanca (2 Modelos con Grid Search Manual) ---

# --- Modelo 1: K-Means (Caja Blanca) ---
print("INICIANDO: Tarea 3 - Modelo 1: K-Means (Fuerza Bruta Manual)")

# Definimos la grilla de hiperparámetros
param_grid_kmeans = {
    'n_clusters': [3, 4, 5, 6, 7]
}

best_score_kmeans = -1  # Guardamos la mejor puntuación (silueta va de -1 a 1)
best_params_kmeans = {}
best_model_kmeans = None

# Bucle de Grid Search (fuerza bruta) manual
for params in ParameterGrid(param_grid_kmeans):
    kmeans = KMeans(init='k-means++', n_init=10, random_state=42, **params)
    kmeans.fit(X_scaled)
    
    # Calculamos la métrica sobre TODOS los datos
    score = silhouette_score(X_scaled, kmeans.labels_)
    
    if score > best_score_kmeans:
        best_score_kmeans = score
        best_params_kmeans = params
        best_model_kmeans = kmeans

print("K-Means - Optimización completada.")
print(f"Mejor Puntuación de Silueta: {best_score_kmeans:.4f}")
print(f"Mejores Hiperparámetros: {best_params_kmeans}")
print("---" * 10)


# --- Modelo 2: DBSCAN (Caja Blanca) ---
print("INICIANDO: Tarea 3 - Modelo 2: DBSCAN (Fuerza Bruta Manual)")

# Definimos la grilla de hiperparámetros
# Aumentamos 'eps' (0.4 falló, probemos más alto)
param_grid_dbscan = {
    'eps': [0.5, 0.6, 0.7],  
    'min_samples': [5, 10, 15]
}

best_score_dbscan = -1
best_params_dbscan = {}
best_model_dbscan = None

# Bucle de Grid Search (fuerza bruta) manual
for params in ParameterGrid(param_grid_dbscan):
    dbscan = DBSCAN(**params)
    dbscan.fit(X_scaled)
    
    labels = dbscan.labels_
    # Contamos cuántos clusters encontró (sin incluir el ruido '-1')
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    
    # *** ESTA ES LA LÍNEA QUE EVITA EL 'nan' ***
    # Solo calculamos la silueta si encontramos 2 o más clusters
    if n_clusters >= 2:
        score = silhouette_score(X_scaled, labels)
        if score > best_score_dbscan:
            best_score_dbscan = score
            best_params_dbscan = params
            best_model_dbscan = dbscan

print("DBSCAN - Optimización completada.")
# Verificamos si encontramos un resultado
if best_score_dbscan == -1:
    print("DBSCAN no encontró 2 o más clusters con los parámetros probados.")
else:
    print(f"Mejor Puntuación de Silueta: {best_score_dbscan:.4f}")
    print(f"Mejores Hiperparámetros: {best_params_dbscan}")
print("---" * 10)


# --- 4. Reporte Final (Esta es tu "Evidencia de Interfaz") ---
print("\n========== REPORTE FINAL TAREA 3 (PROBLEMA DE SALUD) ==========")
print("El sistema ha segmentado pacientes usando Grid Search (fuerza bruta manual).")

print("\nResultados K-Means (Segmentación de Pacientes):")
print(f"  - Mejor Métrica (Silueta): {best_score_kmeans:.4f}")
print(f"  - Mejor Configuración (Grupos): {best_params_kmeans}")
print(f"  - Modelo Final: {best_model_kmeans}")

print("\nResultados DBSCAN (Segmentación por Densidad):")
if best_score_dbscan == -1:
    print("  - Mejor Métrica (Silueta): N/A (No se formaron clusters válidos)")
    print("  - Mejor Configuración: N/A")
else:
    print(f"  - Mejor Métrica (Silueta): {best_score_dbscan:.4f}")
    print(f"  - Mejor Configuración: {best_params_dbscan}")
    print(f"  - Modelo Final: {best_model_dbscan}")
print("===============================================================")
