# Gêmeo Digital da Estufa

Projeto de gêmeo digital para uma estufa inteligente, com orquestração de decisões de irrigação, ventilação e iluminação a partir de modelos de machine learning, MQTT para telemetria e Elasticsearch para persistência de eventos.

Você pode acessar o simulador da parte física atráves desse link: [https://wokwi.com/projects/466189353757313025](https://wokwi.com/projects/466189353757313025).

## Visão geral

O projeto é composto por três etapas principais:

- treinamento dos modelos preditivos;
- processamento da telemetria recebida via MQTT;
- gravação dos eventos e decisões no Elasticsearch.

O orquestrador também consegue operar em modo de teste offline para validar o pipeline sem depender do broker MQTT.

## Estrutura

- `orquestrador_gemeo.py`: recebe telemetria, executa as inferências e envia os comandos.
- `treinar_irrigacao.py`: gera e treina o modelo de irrigação.
- `treinar_temperatura.py`: gera e treina o modelo térmico com série temporal.
- `treinar_iluminacao.py`: gera e treina o modelo de iluminação.
- `modelo_*.pkl`: artefatos salvos pelos scripts de treinamento.
- `requirements.txt`: dependências do projeto.

## Requisitos

- Python 3.12 ou compatível.
- Docker com Elasticsearch exposto na porta `9200`.
- Acesso ao broker MQTT do HiveMQ Cloud configurado por variáveis de ambiente.

## Instalação

Crie e ative o ambiente virtual, depois instale as dependências:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Variáveis de ambiente

O orquestrador lê as credenciais do MQTT do ambiente:

- `MQTT_BROKER`
- `MQTT_USER`
- `MQTT_PASSWORD`

Opcionalmente, você pode sobrescrever o endpoint do Elasticsearch com:

- `ELASTICSEARCH_URL`

Exemplo no .env:

```powershell
$env:MQTT_BROKER = "seu-broker.hivemq.cloud"
$env:MQTT_USER = "seu-usuario"
$env:PORT = "8883"
$env:MQTT_PASSWORD = "sua-senha"
$env:ELASTICSEARCH_URL = "http://127.0.0.1:9200"
```

## Treinamento dos modelos

Execute os scripts na ordem desejada para recriar os artefatos `.pkl`:

```powershell
.\.venv\Scripts\python.exe treinar_irrigacao.py
.\.venv\Scripts\python.exe treinar_temperatura.py
.\.venv\Scripts\python.exe treinar_iluminacao.py
```

Ao final, os arquivos `modelo_irrigacao.pkl`, `modelo_temperatura_v2.pkl` e `modelo_iluminacao.pkl` serão atualizados.

## Execução do orquestrador

### Teste offline

Valida o pipeline de inferência e o envio ao Elasticsearch sem conectar ao MQTT:

```powershell
.\.venv\Scripts\python.exe orquestrador_gemeo.py --testar-pipeline
```

### Execução normal

Inicia a conexão com o MQTT, recebe telemetria e publica comandos:

```powershell
.\.venv\Scripts\python.exe orquestrador_gemeo.py
```

## Elasticsearch via Docker

O orquestrador espera um Elasticsearch acessível em `http://127.0.0.1:9200` por padrão. Se o container estiver em outra máquina ou porta, ajuste `ELASTICSEARCH_URL`.

## Configuração do Docker

Execute o seguinte comando de instalção docker para esse projeto:

```powershell
docker run -d --name elasticsearch-estufa -p 9200:9200 -e "discovery.type=single-node" -e "xpack.security.enabled=false" docker.elastic.co/elasticsearch/elasticsearch:8.13.0
```

Verifique se o contânier está funcionando: 

```powershell
docker ps -a
```

Se ele aparecer como "Exited" (Parado): O contêiner foi criado, mas está desligado. Basta iniciá-lo com:

```powershell
docker start elasticsearch-estufa
```

## Fluxo da telemetria

1. A telemetria chega no tópico `estufa/telemetria/sensores`.
2. O orquestrador lê os campos `temperatura`, `umidade_solo_bruta` e `luz_bruta`.
3. Os modelos geram decisões para irrigação, ventilação e iluminação.
4. O documento enriquecido é salvo no Elasticsearch.
5. Em modo normal, os comandos são publicados nos tópicos MQTT de saída.

## Observações

- Os scripts de treinamento usam dados sintéticos para demonstração.
- O modo `--testar-pipeline` é útil para validar a integração local antes de conectar o broker.
- Se a conexão com o Elasticsearch falhar, o orquestrador continua executando, mas não persiste os eventos.
- Até o momento, apenas o modelo de temperatura utiliza de séries temporais.