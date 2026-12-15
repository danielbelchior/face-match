# face-match

Microserviço leve de reconhecimento facial para anunciar quem tocou a campainha (Ring → Home Assistant → Alexa).

- Detecção: OpenCV **YuNet**; reconhecimento: OpenCV **SFace** (modelos ONNX do OpenCV Zoo)
- Só CPU, não precisa de AVX2 nem GPU; dependências: `opencv-python-headless` e `numpy`
- Servidor HTTP da biblioteca padrão do Python, sem banco de dados: as fotos ficam em `faces/<Nome>/`

## Instalação (Debian / LXC)

```bash
git clone https://github.com/danielbelchior/face-match /opt/face-match
cd /opt/face-match
python3 -m venv venv && venv/bin/pip install -r requirements.txt
bash download_models.sh
cp deploy/env.example .env          # troque FACE_API_KEY
cp deploy/face-match.service /etc/systemd/system/
systemctl daemon-reload && systemctl enable --now face-match
journalctl -u face-match -f
```

## API

O corpo das requisições é a imagem crua (JPEG/PNG). Se `FACE_API_KEY` estiver definida, envie o header `X-API-Key`.

| Método | Rota | Descrição |
|---|---|---|
| POST | `/reconhecer` | Retorna `{"nomes": [...], "rostos": [...], "ms": N}` |
| POST | `/cadastrar?nome=Luiza` | Guarda a foto em `faces/Luiza/` e adiciona ao banco |
| GET | `/pessoas` | Quantas fotos cada pessoa tem |
| POST | `/recarregar` | Relê a pasta `faces/` |

```bash
K="X-API-Key: troque-isto"
curl -H "$K" --data-binary @luiza1.jpg "http://192.168.1.30:8099/cadastrar?nome=Luiza"
curl -H "$K" --data-binary @teste.jpg  http://192.168.1.30:8099/reconhecer
```

Cada rosto em `rostos` traz `nome` (ou `null`), `melhor_candidato`, `similaridade` (cosseno), `score_deteccao` e `caixa`.

## Configuração (`.env`)

| Variável | Padrão | |
|---|---|---|
| `FACE_PORT` | `8099` | Porta HTTP |
| `FACE_THRESHOLD` | `0.40` | Similaridade mínima para aceitar um nome (o OpenCV recomenda 0.363 para o SFace) |
| `FACE_API_KEY` | vazio | Exige o header `X-API-Key` quando definida |
| `FACE_KEEP_UNKNOWN` | `200` | Snapshots com rostos desconhecidos guardados em `desconhecidos/` (0 desliga) |
| `FACE_DIR` | pasta do script | Onde ficam `models/`, `faces/` e `desconhecidos/` |

## Dicas

- Cadastre 3–5 fotos por pessoa, de preferência **tiradas pela própria Ring** (ângulo de cima, IR à noite). A pasta `desconhecidos/` é uma boa fonte: mova a foto para `faces/<Nome>/` e chame `/recarregar`.
- Ajuste o limiar olhando `similaridade` e `melhor_candidato` dos toques reais.
- Cadastre apenas pessoas que concordaram (dados faciais são dados biométricos pelo RGPD/AVG). Tudo roda localmente.

## Home Assistant

Veja [`homeassistant/`](homeassistant/): `shell_command` que envia o snapshot e uma automação que anuncia na Alexa via [Alexa Media Player](https://github.com/alandtse/alexa_media_player). Se o `camera.snapshot` reclamar do caminho, adicione `/config/www` a `homeassistant: allowlist_external_dirs`.
