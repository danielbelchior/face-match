# face-match

Microserviço leve de reconhecimento facial para anunciar quem tocou a campainha (Ring → Home Assistant → Alexa).

- Detecção: OpenCV **YuNet**; reconhecimento: OpenCV **SFace** (modelos ONNX do OpenCV Zoo)
- Só CPU, não precisa de AVX2 nem GPU; dependências: `opencv-python-headless` e `numpy`
- Servidor HTTP da biblioteca padrão do Python, sem banco de dados: as fotos ficam em `faces/<Nome>/`
- Interface web em `http://<host>:8099/` para ver pessoas, fotos, desconhecidos, matches e requisições

## Interface web

Abra `http://192.168.1.30:8099/`. Se houver `FACE_API_KEY`, a página pede a chave uma vez e a guarda num cookie.

- **Pessoas**: pastas de `faces/` com as fotos; borda vermelha = foto sem rosto detectado (ignorada). Adicionar fotos, criar pessoa, apagar foto.
- **Desconhecidos**: snapshots com rostos não reconhecidos. Abra a foto e **clique em cada rosto para dar um nome**; o recorte daquele rosto vira uma foto da pessoa. “Próximo sem nome” pula para o rosto seguinte.
- **Matches**: últimos `/reconhecer` com miniatura, nomes e similaridade; abra para ver as caixas e nomear ou corrigir qualquer rosto do mesmo jeito.
- **Requisições**: log das chamadas à API (rota, status, tempo, IP, detalhe), persistido em `log.jsonl` (últimas 500).
- Botões **Recarregar banco** (relê `faces/`), **Atualizar** e **Testar foto** (envia uma imagem para `/reconhecer`).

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

O corpo das requisições é a imagem crua (JPEG/PNG). Se `FACE_API_KEY` estiver definida, envie o header `X-API-Key` (a UI usa o cookie `face_key`).

| Método | Rota | Descrição |
|---|---|---|
| POST | `/reconhecer` | Reconhece todos os rostos: `{"nomes": [...], "desconhecidos": N, "anuncio": "...", "rostos": [...], "ms": N}` |
| POST | `/cadastrar?nome=Luiza` | Guarda a foto em `faces/Luiza/` e adiciona ao banco |
| GET | `/pessoas` | Quantas fotos cada pessoa tem |
| POST | `/recarregar` | Relê a pasta `faces/` |
| GET | `/api/estado` | Pessoas, fotos, desconhecidos e configuração |
| GET | `/api/log?tipo=match\|todos&n=150` | Últimas requisições |
| GET | `/api/rostos?caminho=<caminho>` | Detecta e reconhece os rostos de uma foto guardada |
| POST | `/api/atribuir?origem=<caminho>&nome=X&caixa=x,y,w,h` | Cadastra o rosto daquela caixa (sem `caixa`: o maior rosto) de uma foto de `desconhecidos/` ou `historico/` |
| DELETE | `/api/foto?caminho=<caminho>` | Apaga uma foto |
| GET | `/img/<caminho>?w=240` | Imagem, com miniatura opcional |

```bash
K="X-API-Key: troque-isto"
curl -H "$K" --data-binary @luiza1.jpg "http://192.168.1.30:8099/cadastrar?nome=Luiza"
curl -H "$K" --data-binary @teste.jpg  http://192.168.1.30:8099/reconhecer
```

Cada rosto em `rostos` (da esquerda para a direita) traz `nome` (ou `null`), `melhor_candidato`, `similaridade` (cosseno), `score_deteccao` e `caixa`.
Cada pessoa é atribuída a no máximo um rosto (o mais parecido), então a mesma pessoa não aparece duas vezes.

`anuncio` já vem pronto para falar, com todo mundo: `"Daniel, Luiza e mais uma pessoa estão na porta."`. Fica vazio quando ninguém é reconhecido.

## Configuração (`.env`)

| Variável | Padrão | |
|---|---|---|
| `FACE_PORT` | `8099` | Porta HTTP |
| `FACE_THRESHOLD` | `0.40` | Similaridade mínima para aceitar um nome (o OpenCV recomenda 0.363 para o SFace) |
| `FACE_API_KEY` | vazio | Exige o header `X-API-Key` quando definida |
| `FACE_KEEP_UNKNOWN` | `200` | Snapshots com rostos desconhecidos guardados em `desconhecidos/` (0 desliga) |
| `FACE_KEEP_HISTORY` | `100` | Snapshots de todos os `/reconhecer` guardados em `historico/`, usados na aba Matches (0 desliga) |
| `FACE_DIR` | pasta do script | Onde ficam `models/`, `faces/`, `desconhecidos/`, `historico/` e `log.jsonl` |

## Dicas

- Cadastre 3–5 fotos por pessoa, de preferência **tiradas pela própria Ring** (ângulo de cima, IR à noite). A aba **Desconhecidos** da interface é a forma mais fácil de fazer isso.
- Ajuste o limiar olhando `similaridade` e `melhor_candidato` dos toques reais.
- Cadastre apenas pessoas que concordaram (dados faciais são dados biométricos pelo RGPD/AVG). Tudo roda localmente.

## Home Assistant

Veja [`homeassistant/automation.yaml`](homeassistant/automation.yaml): um pacote com o `shell_command` e a automação (toque da Ring via ring-mqtt → snapshot → `/reconhecer` → anúncio na Alexa com todos os nomes, via integração Alexa Devices). Copie para `/config/packages/` e reinicie o HA. O snapshot fica em `/config/media/face_match/` (não em `/config/www`, que é acessível sem login); `/config/media` precisa estar em `homeassistant: allowlist_external_dirs`.
