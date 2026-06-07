import paho.mqtt.client as mqtt
import json
import joblib
import random
import ssl
import warnings
import argparse
import sys
from dotenv import load_dotenv
import os

load_dotenv()  # Carrega variáveis de ambiente do arquivo .env

warnings.filterwarnings("ignore", category=UserWarning)

# --- Configurações HiveMQ Cloud ---
MQTT_BROKER = os.getenv("MQTT_BROKER")
MQTT_PORT = 8883
MQTT_USER = os.getenv("MQTT_USER")
MQTT_PASSWORD = os.getenv("MQTT_PASSWORD")

# --- Tópicos ---
TOPIC_TELEMETRIA = "estufa/telemetria/sensores"
TOPIC_CMD_IRRIGACAO = "estufa/comandos/irrigacao"
TOPIC_CMD_VENTILACAO = "estufa/comandos/ventilacao"
TOPIC_CMD_LAMPADA = "estufa/comandos/lampada" # Novo Tópico

# --- Carregando os Modelos ---
try:
    modelo_irrigacao = joblib.load('modelo_irrigacao.pkl')
    modelo_temperatura = joblib.load('modelo_temperatura.pkl')
    modelo_iluminacao = joblib.load('modelo_iluminacao.pkl') # Novo Modelo
except FileNotFoundError as e:
    print(f"Erro ao carregar os modelos: {e}. Rode os scripts de treinamento primeiro.")
    sys.exit(1)

def executar_pipeline_predicao(payload_str, modo_teste=False, mqtt_client=None):
    try:
        # Fase de parsing e validação estrutural do JSON
        dados = json.loads(payload_str)
        umidade_solo = dados.get("umidade_solo_bruta")
        temp_interna = dados.get("temperatura")
        luz_bruta = dados.get("luz_bruta")
        
        if None in (umidade_solo, temp_interna, luz_bruta):
            print("Aviso: Chaves vitais ausentes no JSON. Abortando predição.")
            return

        # Simulação de APIs Externas
        chance_chuva = random.uniform(0, 100)
        temp_externa = random.uniform(20.0, 35.0)
        nuvens_api = random.uniform(0, 100)
        
        # Predições dos Modelos de ML
        pred_irrigacao = modelo_irrigacao.predict([[umidade_solo, chance_chuva]])[0]
        pred_ventilacao = modelo_temperatura.predict([[temp_interna, temp_externa, luz_bruta]])[0]
        pred_iluminacao = modelo_iluminacao.predict([[luz_bruta, nuvens_api]])[0]
        
        # Logs
        print(f"Sensores -> Solo: {umidade_solo} | Temp Int: {temp_interna}ºC | Luz: {luz_bruta}")
        print(f"APIs Sim -> Chuva: {chance_chuva:.1f}% | Temp Ext: {temp_externa:.1f}ºC | Nuvens: {nuvens_api:.1f}%")
        print(f"Comandos -> Bomba: {'LIGA' if pred_irrigacao else 'DESLIGA'} | "
              f"Vento: {'LIGA' if pred_ventilacao else 'DESLIGA'} | "
              f"Luz: {'LIGA' if pred_iluminacao else 'DESLIGA'}")
        print("-" * 70)
        
        # Publicação (ignorada se estivermos apenas testando a pipeline)
        if not modo_teste and mqtt_client is not None:
            mqtt_client.publish(TOPIC_CMD_IRRIGACAO, str(pred_irrigacao))
            mqtt_client.publish(TOPIC_CMD_VENTILACAO, str(pred_ventilacao))
            mqtt_client.publish(TOPIC_CMD_LAMPADA, str(pred_iluminacao))

    except json.JSONDecodeError:
        print("Erro: Falha na fase de parsing. Payload inválido.")

def on_connect(client, userdata, flags, rc):
    print(f"Conectado ao Gêmeo Digital! Código: {rc}")
    client.subscribe(TOPIC_TELEMETRIA)
    print("Monitorando telemetria...\n")

def on_message(client, userdata, msg):
    executar_pipeline_predicao(msg.payload.decode('utf-8'), modo_teste=False, mqtt_client=client)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Orquestrador do Gêmeo Digital da Estufa")
    parser.add_argument("--testar-pipeline", action="store_true", help="Executa um teste da fase de parsing e modelos sem conectar ao MQTT")
    args = parser.parse_args()

    if args.testar_pipeline:
        print("=== INICIANDO TESTE DE PIPELINE (OFFLINE) ===")
        # Injeta um payload simulado para verificar a integridade da fase de parsing e inferência
        payload_teste = json.dumps({"temperatura": 32.5, "umidade_ar": 60.0, "luz_bruta": 3800, "umidade_solo_bruta": 3500, "co2_bruto": 400})
        executar_pipeline_predicao(payload_teste, modo_teste=True)
        print("Teste de pipeline concluído com sucesso.")
        sys.exit(0)

    # Execução normal em produção
    client = mqtt.Client(client_id="OrquestradorGemeoDigital_V3")
    client.tls_set(tls_version=ssl.PROTOCOL_TLS)
    client.username_pw_set(MQTT_USER, MQTT_PASSWORD)
    client.on_connect = on_connect
    client.on_message = on_message

    print("Conectando ao broker MQTT...")
    client.connect(MQTT_BROKER, MQTT_PORT, 60)
    client.loop_forever()