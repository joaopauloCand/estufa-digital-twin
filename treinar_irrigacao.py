import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# ---------------------------------------------------------
# ETAPA 1: Geração de Dados Sintéticos (Mock Data)
# ---------------------------------------------------------
print("Gerando dataset sintético...")
np.random.seed(42)
n_amostras = 1000

# Simulando leituras brutas do sensor do Wokwi (0 a 4095)
# Valores mais próximos de 4095 significam solo seco, próximos de 0 é solo encharcado
umidade_solo_bruta = np.random.randint(1000, 4095, n_amostras) 

# Simulando uma API de clima: % de chance de chover nas próximas horas
chance_chuva_api = np.random.uniform(0, 100, n_amostras)

dataset = pd.DataFrame({
    'umidade_solo_bruta': umidade_solo_bruta,
    'chance_chuva_api': chance_chuva_api
})

# Regra de negócio (Target/Label) para ensinar o modelo:
# SE o solo estiver muito seco (> 3000) E a chance de chuva for baixa (< 40%) -> Ligar Irrigação (1)
# CASO CONTRÁRIO -> Desligar/Manter desligada a Irrigação (0)
def definir_irrigacao(row):
    if row['umidade_solo_bruta'] > 3000 and row['chance_chuva_api'] < 40.0:
        return 1
    return 0

dataset['acao_irrigar'] = dataset.apply(definir_irrigacao, axis=1)

# ---------------------------------------------------------
# ETAPA 2: Treinamento do Modelo de Machine Learning
# ---------------------------------------------------------
print("Treinando o Gestor de Irrigação...")

# Separando as variáveis (Features) e a resposta (Target)
X = dataset[['umidade_solo_bruta', 'chance_chuva_api']]
y = dataset['acao_irrigar']

# Dividindo 80% para treino e 20% para teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Criando e treinando a Árvore de Decisão
modelo = DecisionTreeClassifier(max_depth=4, random_state=42)
modelo.fit(X_train, y_train)

# ---------------------------------------------------------
# ETAPA 3: Avaliação e Exportação
# ---------------------------------------------------------
previsoes = modelo.predict(X_test)
acuracia = accuracy_score(y_test, previsoes)

print(f"\nAcurácia do Modelo: {acuracia * 100:.2f}%")
print("\nRelatório de Classificação:")
print(classification_report(y_test, previsoes))

# Salvando o modelo treinado em um arquivo
nome_arquivo = 'modelo_irrigacao.pkl'
joblib.dump(modelo, nome_arquivo)
print(f"Modelo salvo com sucesso como '{nome_arquivo}'.")