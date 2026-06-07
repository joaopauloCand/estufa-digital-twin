import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

print("Gerando dataset de iluminação sintético...")
np.random.seed(42)
n_amostras = 1500

# Simulando a luz física (0 a 4095) e uma API de nuvens (0 a 100%)
luz_bruta = np.random.randint(0, 4095, n_amostras)
nuvens_api = np.random.uniform(0, 100, n_amostras)

dataset = pd.DataFrame({
    'luz_bruta': luz_bruta,
    'nuvens_api': nuvens_api
})

# Regra de negócio (Target):
# Ligar Lâmpada (1) SE:
# - Estiver anoitecendo/escuro (luz > 3500)
# - OU se a luz estiver média (entre 2000 e 3500) MAS o céu estiver muito nublado (> 60%)
def definir_iluminacao(row):
    if row['luz_bruta'] > 3500:
        return 1
    elif 2000 <= row['luz_bruta'] <= 3500 and row['nuvens_api'] > 60.0:
        return 1
    return 0

dataset['acao_iluminar'] = dataset.apply(definir_iluminacao, axis=1)

print("Treinando o Gestor de Iluminação (Regressão Logística)...")
X = dataset[['luz_bruta', 'nuvens_api']]
y = dataset['acao_iluminar']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Usando Regressão Logística para classificação binária rápida
modelo_lr = LogisticRegression(random_state=42)
modelo_lr.fit(X_train, y_train)

previsoes = modelo_lr.predict(X_test)
print(f"Acurácia do Modelo de Iluminação: {accuracy_score(y_test, previsoes) * 100:.2f}%")

joblib.dump(modelo_lr, 'modelo_iluminacao.pkl')
print("Modelo salvo como 'modelo_iluminacao.pkl'.")