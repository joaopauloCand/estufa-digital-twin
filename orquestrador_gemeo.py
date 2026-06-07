import paho.mqtt.client as mqtt
import json
import joblib
import random
import ssl
import warnings
import argparse
import os
from dotenv import load_dotenv
import sys
from datetime import datetime, timezone
from elasticsearch import Elasticsearch

warnings.filterwarnings("ignore", category=UserWarning)

# Carrega arquivo .env se existir (facilita execução local)
load_dotenv()

# --- Configurações HiveMQ Cloud ---
MQTT_BROKER = os.getenv("MQTT_BROKER")
MQTT_PORT = int(os.getenv("MQTT_PORT", "8883"))
MQTT_USER = os.getenv("MQTT_USER")
MQTT_PASSWORD = os.getenv("MQTT_PASSWORD")

# --- Configurações do Banco de Dados ---
# Conectando ao Elasticsearch local via Docker (sobrescrevível por ELASTICSEARCH_URL)
ELASTICSEARCH_URL = os.getenv("ELASTICSEARCH_URL", "http://127.0.0.1:9200")
es_client = Elasticsearch(ELASTICSEARCH_URL)
ES_INDEX = "elasticsearch-estufa"

# --- Tópicos ---
TOPIC_TELEMETRIA = "estufa/telemetria/sensores"
TOPIC_CMD_IRRIGACAO = "estufa/comandos/irrigacao"
TOPIC_CMD_VENTILACAO = "estufa/comandos/ventilacao"
TOPIC_CMD_LAMPADA = "estufa/comandos/lampada"

# --- Carregando os Modelos ---
try:
    modelo_irrigacao = joblib.load('modelo_irrigacao.pkl')
    modelo_temperatura_v2 = joblib.load('modelo_temperatura_v2.pkl')
    modelo_iluminacao = joblib.load('modelo_iluminacao.pkl')
except FileNotFoundError as e:
    print(f"Erro ao carregar os modelos: {e}. Rode os scripts de treinamento primeiro.")
    sys.exit(1)

def indexar_no_banco(documento):
    """Envia o documento completo para o Elasticsearch"""
    try:
        res = es_client.index(index=ES_INDEX, document=documento)
        print(f"[Banco de Dados] Registro salvo com sucesso. ID: {res['_id']}")
    except Exception as e:
        print(f"[Banco de Dados] Erro ao indexar documento: {e}")

# Por enquanto, apenas a temperatura tem um modelo preditivo com série temporal. As outras decisões continuam baseadas em ML clássico (sem features temporais).
def obter_contexto_temporal_es(minutos=15):
    """
    Busca os dados dos últimos N minutos no Elasticsearch para calcular a inércia térmica.
    """
    try:
        query = {
            "size": 200, # Limite de segurança de documentos
            "sort": [{"@timestamp": {"order": "desc"}}], # Pega os mais recentes primeiro
            "query": {
                "range": {
                    "@timestamp": {
                        "gte": f"now-{minutos}m"
                    }
                }
            }
        }
        res = es_client.search(index=ES_INDEX, body=query)
        hits = res['hits']['hits']
        
        if not hits:
            return None, 0.0 # Sem histórico
            
        # Extrai todas as temperaturas encontradas no período
        temps = [hit['_source']['temperatura'] for hit in hits if 'temperatura' in hit['_source']]
        
        if len(temps) < 2:
            return temps[0] if temps else None, 0.0
            
        # Cálculo das features temporais
        media_15m = sum(temps) / len(temps)
        
        # Como os dados estão em ordem decrescente (mais novo no índice 0):
        # Tendência = (Temperatura Atual) - (Temperatura de 15 min atrás)
        tendencia = temps[0] - temps[-1] 
        
        return round(media_15m, 2), round(tendencia, 2)
        
    except Exception as e:
        print(f"[Aviso] Falha ao buscar histórico no ES: {e}")
        return None, 0.0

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

        # Adicionando o Timestamp (para séries temporais)
        timestamp_atual = datetime.now(timezone.utc).isoformat()
        dados['@timestamp'] = timestamp_atual

        # Simulação de APIs Externas
        chance_chuva = random.uniform(0, 100)
        temp_externa = random.uniform(20.0, 35.0)
        nuvens_api = random.uniform(0, 100)
        
        # Enriquecendo o JSON com os dados da API
        dados['api_chance_chuva'] = round(chance_chuva, 2)
        dados['api_temp_externa'] = round(temp_externa, 2)
        dados['api_cobertura_nuvens'] = round(nuvens_api, 2)
        
        # Predição tradicional de irrigação (baseada em ML clássico)
        pred_irrigacao = int(modelo_irrigacao.predict([[umidade_solo, chance_chuva]])[0])

        # Pipeline Térmico utilizando ML com série temporal (modelo_temperatura_v2)
        temp_media_15m, tendencia_temp = obter_contexto_temporal_es(minutos=15)
        
        # Se for a primeira vez rodando (banco vazio), assumimos que a média é a temperatura atual
        if temp_media_15m is None:
            temp_media_15m = temp_interna

        # Predições do Modelo de ML com série temporal
        pred_ventilacao = int(modelo_temperatura_v2.predict([[
            temp_interna, 
            temp_media_15m, 
            tendencia_temp, 
            temp_externa, 
            luz_bruta
        ]])[0])

        # Enriquecendo o JSON para salvar no banco
        dados['inercia_temp_media_15m'] = temp_media_15m
        dados['inercia_tendencia_temp'] = tendencia_temp

        # Predição de iluminação (baseada em ML clássico)
        pred_iluminacao = int(modelo_iluminacao.predict([[luz_bruta, nuvens_api]])[0])
        
        # Enriquecendo o JSON com as decisões do ML
        dados['decisao_irrigacao'] = pred_irrigacao
        dados['decisao_ventilacao'] = pred_ventilacao
        dados['decisao_iluminacao'] = pred_iluminacao
        
        # Logs
        print(f"[{timestamp_atual}]")
        print(f"Sensores -> Solo: {umidade_solo} | Temp Int: {temp_interna}ºC | Luz: {luz_bruta}")
        print(f"Comandos -> Bomba: {'LIGA' if pred_irrigacao else 'DESLIGA'} | "
              f"Vento: {'LIGA' if pred_ventilacao else 'DESLIGA'} | "
              f"Luz: {'LIGA' if pred_iluminacao else 'DESLIGA'}")
        
        # Indexando no Elasticsearch
        indexar_no_banco(dados)
        print("-" * 70)
        
        # Publicação no MQTT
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

    # Verifica a conexão com o banco antes de iniciar
    if not es_client.ping():
        print(f"AVISO: Elasticsearch não encontrado em {ELASTICSEARCH_URL}. O orquestrador rodará, mas os dados não serão salvos.")

    # Teste offline da pipeline de predição
    if args.testar_pipeline:
        print("=== INICIANDO TESTE DE PIPELINE (OFFLINE) ===")
        payload_teste = json.dumps({"temperatura": 32.5, "umidade_ar": 60.0, "luz_bruta": 3800, "umidade_solo_bruta": 3500, "co2_bruto": 400})
        executar_pipeline_predicao(payload_teste, modo_teste=True)
        print("Teste de pipeline concluído com sucesso.")
        sys.exit(0)

    client = mqtt.Client(client_id="OrquestradorGemeoDigital_V4")
    client.tls_set(tls_version=ssl.PROTOCOL_TLS)
    client.username_pw_set(MQTT_USER, MQTT_PASSWORD)
    client.on_connect = on_connect
    client.on_message = on_message

    print("Conectando ao broker MQTT...")
    client.connect(MQTT_BROKER, MQTT_PORT, 60)
    client.loop_forever()