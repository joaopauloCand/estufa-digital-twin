import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

print("Gerando série temporal sintética contínua...")
np.random.seed(42)
n_amostras = 2000

# 1. Simular uma linha do tempo contínua (ex: leituras a cada 1 minuto)
tempo = pd.date_range(start="2026-06-01", periods=n_amostras, freq="1min")

# Simular a temperatura como uma onda suave (ciclo diário) com um pouco de ruído do sensor
onda_senoidal = np.sin(np.linspace(0, 10 * np.pi, n_amostras))
temp_interna = 25.0 + (onda_senoidal * 8.0) + np.random.normal(0, 0.5, n_amostras)

df = pd.DataFrame({"timestamp": tempo, "temp_atual": temp_interna})

# Simulando dados complementares
df["luz_bruta"] = np.where(df["temp_atual"] > 27, np.random.randint(500, 1500, n_amostras), np.random.randint(3000, 4000, n_amostras))
df["temp_externa_api"] = df["temp_atual"] - 2.0 + np.random.normal(0, 1.0, n_amostras)

# Criamos a variável "temp_media_15m": qual foi a média da temperatura nos últimos 15 minutos?
df["temp_media_15m"] = df["temp_atual"].rolling(window=15).mean()

# Criamos a "tendencia_temp": A temperatura subiu ou desceu nos últimos 15 minutos? (Delta T)
df["tendencia_temp"] = df["temp_atual"] - df["temp_atual"].shift(15)

# A pergunta não é mais "Está quente agora?", mas sim: "A temperatura VAI ultrapassar 30ºC daqui a 15 minutos?"
df["temp_futura_15m"] = df["temp_atual"].shift(-15)
df["acao_ventilar"] = np.where(df["temp_futura_15m"] > 30.0, 1, 0)

# Remover as linhas iniciais e finais que ficaram com valores NaN por causa do "shift"
df = df.dropna()

print("Treinando o Otimizador Térmico Preditivo V2...")
features = ["temp_atual", "temp_media_15m", "tendencia_temp", "temp_externa_api", "luz_bruta"]
X = df[features]
y = df["acao_ventilar"]

# Importante: em séries temporais não embaralhamos os dados (shuffle=False) para não vazar o futuro para o passado durante o teste.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

modelo_v2 = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
modelo_v2.fit(X_train, y_train)

previsoes = modelo_v2.predict(X_test)
print(f"Acurácia do Modelo Temporal: {accuracy_score(y_test, previsoes) * 100:.2f}%")

joblib.dump(modelo_v2, 'modelo_temperatura_v2.pkl')
print("Modelo preditivo salvo como 'modelo_temperatura_v2.pkl'.")