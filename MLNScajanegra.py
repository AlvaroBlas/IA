import pandas as pd
# NUEVOS MODELOS: AgglomerativeClustering y SpectralClustering
from sklearn.cluster import AgglomerativeClustering, SpectralClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.model_selection import ParameterGrid
import numpy as np
import warnings

warnings.filterwarnings('ignore')

# --- 1. Cargar y Preparar Datos (Misma sección de antes) ---
data_url = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"
try:
    df = pd.read_csv(data_url)
except Exception as e:
    print(f"Error al cargar datos. {e}")
    exit()

df['sex'] = df['sex'].map({'male': 0, 'female': 1})
df['smoker'] = df['smoker'].map({'no': 0, 'yes': 1})
features = ['bmi', 'smoker', 'charges']
X = df[features]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"Datos de Pacientes cargados y escalados. {X_scaled.shape[0]} muestras, {X_scaled.shape[1]} características.")
print("---" * 10)

# --- 3. MLNS – Caja Negra (2 Modelos con Grid Search Manual) ---

# --- Modelo 1: Agglomerative Clustering (Caja Negra) ---
print("INICIANDO: Tarea 4 - Modelo 1: Agglomerative Clustering (Caja Negra)")

# Definimos la grilla de hiperparámetros
param_grid_agglo = {
    'n_clusters': [3, 4, 5, 6, 7],
    # 'linkage' es el criterio de unión (el "por qué" es caja negra)
    'linkage': ['ward', 'complete', 'average']
}

best_score_agglo = -1
best_params_agglo = {}
best_model_agglo = None

# Bucle de Grid Search (fuerza bruta) manual
for params in ParameterGrid(param_grid_agglo):
    # 'ward' solo funciona con n_clusters, así que lo manejamos
    if params['linkage'] != 'ward' and 'n_clusters' not in params:
        # Otros linkages pueden no necesitar n_clusters a priori, pero lo forzamos
        continue
        
    model = AgglomerativeClustering(**params)
    # Hacemos fit_predict para obtener las etiquetas
    labels = model.fit_predict(X_scaled)
    
    score = silhouette_score(X_scaled, labels)
    
    if score > best_score_agglo:
        best_score_agglo = score
        best_params_agglo = params
        best_model_agglo = model

print("Agglomerative - Optimización completada.")
print(f"Mejor Puntuación de Silueta: {best_score_agglo:.4f}")
print(f"Mejores Hiperparámetros: {best_params_agglo}")
print("---" * 10)


# --- Modelo 2: Spectral Clustering (Caja Negra) ---
print("INICIANDO: Tarea 4 - Modelo 2: Spectral Clustering (Caja Negra)")

param_grid_spectral = {
    'n_clusters': [3, 4, 5, 6, 7],
    # 'affinity' es cómo mide la "cercanía" (la parte caja negra)
    'affinity': ['nearest_neighbors', 'rbf']
}

best_score_spectral = -1
best_params_spectral = {}
best_model_spectral = None

for params in ParameterGrid(param_grid_spectral):
    model = SpectralClustering(random_state=42, n_init=10, **params)
    labels = model.fit_predict(X_scaled)
    
    # Evitar error si se encuentra 1 solo cluster
    if len(set(labels)) >= 2:
        score = silhouette_score(X_scaled, labels)
        if score > best_score_spectral:
            best_score_spectral = score
            best_params_spectral = params
            best_model_spectral = model

print("Spectral - Optimización completada.")
if best_score_spectral == -1:
    print("Spectral no encontró 2 o más clusters con los parámetros probados.")
else:
    print(f"Mejor Puntuación de Silueta: {best_score_spectral:.4f}")
    print(f"Mejores Hiperparámetros: {best_params_spectral}")
print("---" * 10)


# --- 4. Reporte Final (Tu "Evidencia de Interfaz") ---
print("\n========== REPORTE FINAL TAREA 4 (PROBLEMA DE SALUD - CAJA NEGRA) ==========")
print("El sistema ha segmentado pacientes usando Grid Search (fuerza bruta manual).")

print("\nResultados Agglomerative Clustering:")
print(f"  - Mejor Métrica (Silueta): {best_score_agglo:.4f}")
print(f"  - Mejor Configuración: {best_params_agglo}")
print(f"  - Modelo Final: {best_model_agglo}")

print("\nResultados Spectral Clustering:")
if best_score_spectral == -1:
    print("  - Mejor Métrica (Silueta): N/A (No se formaron clusters válidos)")
    print("  - Mejor Configuración: N/A")
else:
    print(f"  - Mejor Métrica (Silueta): {best_score_spectral:.4f}")
    print(f"  - Mejor Configuración: {best_params_spectral}")
    print(f"  - Modelo Final: {best_model_spectral}")
print("==========================================================================")
