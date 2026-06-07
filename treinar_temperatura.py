import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

print("Gerando dataset térmico sintético...")
np.random.seed(42)
n_amostras = 1500

# Simulando um clima quente (ex: 20°C a 42°C)
temp_interna = np.random.uniform(20.0, 42.0, n_amostras)
temp_externa_api = np.random.uniform(18.0, 38.0, n_amostras)
luz_bruta = np.random.randint(0, 4095, n_amostras) # LDR do ESP32 (0 a 4095)

dataset = pd.DataFrame({
    'temp_interna': temp_interna,
    'temp_externa_api': temp_externa_api,
    'luz_bruta': luz_bruta
})

# Regra de negócio (Target):
# Ligar ventilação (1) SE:
# - Temperatura interna passar de 30°C
# - OU se estiver entre 27°C e 30°C, mas o sol estiver rachando (luz < 1000 no Wokwi) e lá fora estiver quente.
def definir_ventilacao(row):
    if row['temp_interna'] > 30.0:
        return 1
    elif 27.0 <= row['temp_interna'] <= 30.0 and row['luz_bruta'] < 1000 and row['temp_externa_api'] > 28.0:
        return 1
    return 0

dataset['acao_ventilar'] = dataset.apply(definir_ventilacao, axis=1)

print("Treinando o Otimizador Térmico (Random Forest)...")
X = dataset[['temp_interna', 'temp_externa_api', 'luz_bruta']]
y = dataset['acao_ventilar']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

modelo_rf = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
modelo_rf.fit(X_train, y_train)

previsoes = modelo_rf.predict(X_test)
print(f"Acurácia do Modelo Térmico: {accuracy_score(y_test, previsoes) * 100:.2f}%")

joblib.dump(modelo_rf, 'modelo_temperatura.pkl')
print("Modelo salvo como 'modelo_temperatura.pkl'.")