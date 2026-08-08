import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

def generar_datos():
    """Genera un dataset sintético de ventas basado en inversión en publicidad."""
    np.random.seed(42)
    n_samples = 200
    
    publicidad_tv = np.random.uniform(10, 300, n_samples)
    publicidad_redes = np.random.uniform(5, 150, n_samples)
    
    # Ventas = base + impacto_tv + impacto_redes + ruido
    ventas = 5 + (0.05 * publicidad_tv) + (0.12 * publicidad_redes) + np.random.normal(0, 2, n_samples)
    
    df = pd.DataFrame({
        'Inversion_TV': publicidad_tv,
        'Inversion_Redes': publicidad_redes,
        'Ventas_Unidades': ventas
    })
    return df

def entrenar_modelo():
    print("--- 1. Generando Dataset de Ventas ---")
    df = generar_datos()
    print(df.head())
    
    # Separar variables independientes (X) y dependiente (y)
    X = df[['Inversion_TV', 'Inversion_Redes']]
    y = df['Ventas_Unidades']
    
    # División en conjunto de entrenamiento y prueba
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("\n--- 2. Entrenando Modelo de Regresión Lineal ---")
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Evaluacion
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    print(f"R2 Score (Precisión): {r2:.4f}")
    print(f"RMSE (Error Medio): {rmse:.4f}")
    
    # Predicción de ejemplo
    nueva_inversion = np.array([[150.0, 50.0]]) # 150 en TV, 50 en Redes
    prediccion = model.predict(nueva_inversion)
    print(f"\nPredicción de ventas para $150 en TV y $50 en Redes: {prediccion[0]:.2f} unidades")

if __name__ == "__main__":
    entrenar_modelo()