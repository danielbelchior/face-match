#!/usr/bin/env python3
"""
Microserviço de reconhecimento facial para a campainha.
Detecção: OpenCV YuNet | Reconhecimento: OpenCV SFace (ONNX, só CPU, não precisa de AVX2).

Endpoints (o corpo é a imagem JPEG/PNG crua, ex.: curl --data-binary @foto.jpg):
  POST /reconhecer            -> {"nomes": [...], "rostos": [...]}
  POST /cadastrar?nome=Luiza  -> guarda a foto em faces/Luiza/ e adiciona ao banco
  GET  /pessoas               -> {"Luiza": 4, ...}
  POST /recarregar            -> relê a pasta faces/

Variáveis de ambiente:
  FACE_DIR        pasta base (default: pasta do script)
  FACE_PORT       porta HTTP (default: 8099)
  FACE_THRESHOLD  similaridade mínima, cosseno 0..1 (default: 0.40)
  FACE_API_KEY    se definida, exige o header X-API-Key
  FACE_KEEP_UNKNOWN  quantas fotos de desconhecidos guardar (default: 200, 0 desliga)
"""
import json
import os
import re
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

BASE = Path(os.environ.get("FACE_DIR", Path(__file__).resolve().parent))
MODELS = BASE / "models"
FACES = BASE / "faces"
UNKNOWN = BASE / "desconhecidos"
DET_MODEL = MODELS / "face_detection_yunet_2023mar.onnx"
REC_MODEL = MODELS / "face_recognition_sface_2021dec.onnx"

THRESHOLD = float(os.environ.get("FACE_THRESHOLD", "0.40"))
PORT = int(os.environ.get("FACE_PORT", "8099"))
API_KEY = os.environ.get("FACE_API_KEY", "")
KEEP_UNKNOWN = int(os.environ.get("FACE_KEEP_UNKNOWN", "200"))
MAX_SIDE = 1280          # reduz snapshots grandes para ganhar velocidade
MAX_BODY = 15 * 1024**2  # 15 MB
NAME_RE = re.compile(r"^[\w\- ]{1,40}$", re.UNICODE)

detector = cv2.FaceDetectorYN.create(str(DET_MODEL), "", (320, 320), 0.8, 0.3, 5000)
recognizer = cv2.FaceRecognizerSF.create(str(REC_MODEL), "")
db: dict[str, np.ndarray] = {}  # nome -> (N, 128) embeddings normalizados


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def decode(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("imagem inválida")
    h, w = img.shape[:2]
    scale = MAX_SIDE / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def faces_with_embeddings(img: np.ndarray):
    h, w = img.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(img)
    if faces is None:
        return []
    out = []
    for f in faces:
        aligned = recognizer.alignCrop(img, f)
        emb = recognizer.feature(aligned).flatten().astype(np.float32)
        emb /= np.linalg.norm(emb) + 1e-9
        out.append((f, emb))
    return out


def largest_face_embedding(img: np.ndarray):
    found = faces_with_embeddings(img)
    if not found:
        return None
    return max(found, key=lambda fe: fe[0][2] * fe[0][3])[1]


def load_db():
    db.clear()
    FACES.mkdir(parents=True, exist_ok=True)
    for person_dir in sorted(p for p in FACES.iterdir() if p.is_dir()):
        embs = []
        for photo in sorted(person_dir.iterdir()):
            if photo.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                continue
            try:
                emb = largest_face_embedding(decode(photo.read_bytes()))
            except ValueError:
                emb = None
            if emb is None:
                log(f"aviso: nenhum rosto em {photo}")
                continue
            embs.append(emb)
        if embs:
            db[person_dir.name] = np.stack(embs)
    log(f"banco carregado: { {k: len(v) for k, v in db.items()} }")


def recognize(img: np.ndarray):
    results = []
    for f, emb in faces_with_embeddings(img):
        best, best_sim = None, -1.0
        for name, embs in db.items():
            sim = float(np.max(embs @ emb))
            if sim > best_sim:
                best, best_sim = name, sim
        x, y, w, h = (int(v) for v in f[:4])
        results.append({
            "nome": best if best_sim >= THRESHOLD else None,
            "melhor_candidato": best,
            "similaridade": round(best_sim, 3),
            "score_deteccao": round(float(f[14]), 3),
            "caixa": [x, y, w, h],
        })
    return results


def save_unknown(img: np.ndarray):
    if KEEP_UNKNOWN <= 0:
        return
    UNKNOWN.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(UNKNOWN / f"{time.strftime('%Y%m%d-%H%M%S')}.jpg"), img)
    old = sorted(UNKNOWN.glob("*.jpg"))
    for p in old[:-KEEP_UNKNOWN]:
        p.unlink(missing_ok=True)


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, payload):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self):
        if API_KEY and self.headers.get("X-API-Key") != API_KEY:
            self._send(401, {"erro": "API key inválida"})
            return False
        return True

    def _body(self) -> bytes:
        n = int(self.headers.get("Content-Length", 0))
        if n <= 0 or n > MAX_BODY:
            raise ValueError("corpo vazio ou grande demais")
        return self.rfile.read(n)

    def do_GET(self):
        if not self._authorized():
            return
        if urlparse(self.path).path == "/pessoas":
            self._send(200, {k: len(v) for k, v in db.items()})
        else:
            self._send(404, {"erro": "rota desconhecida"})

    def do_POST(self):
        if not self._authorized():
            return
        url = urlparse(self.path)
        try:
            if url.path == "/reconhecer":
                t0 = time.perf_counter()
                img = decode(self._body())
                faces = recognize(img)
                names = list(dict.fromkeys(f["nome"] for f in faces if f["nome"]))
                if any(f["nome"] is None for f in faces):
                    save_unknown(img)
                ms = int((time.perf_counter() - t0) * 1000)
                log(f"reconhecer: {len(faces)} rosto(s), nomes={names}, {ms} ms")
                self._send(200, {"nomes": names, "rostos": faces, "ms": ms})

            elif url.path == "/cadastrar":
                name = (parse_qs(url.query).get("nome") or [""])[0].strip()
                if not NAME_RE.match(name):
                    raise ValueError("parâmetro 'nome' inválido")
                data = self._body()
                emb = largest_face_embedding(decode(data))
                if emb is None:
                    raise ValueError("nenhum rosto encontrado na foto")
                person_dir = FACES / name
                person_dir.mkdir(parents=True, exist_ok=True)
                (person_dir / f"{uuid.uuid4().hex[:10]}.jpg").write_bytes(data)
                db[name] = np.vstack([db[name], emb]) if name in db else emb[None, :]
                log(f"cadastrado: {name} ({len(db[name])} fotos)")
                self._send(200, {"nome": name, "fotos": len(db[name])})

            elif url.path == "/recarregar":
                load_db()
                self._send(200, {k: len(v) for k, v in db.items()})

            else:
                self._send(404, {"erro": "rota desconhecida"})
        except ValueError as e:
            self._send(400, {"erro": str(e)})

    def log_message(self, *args):
        pass  # o log próprio já basta


if __name__ == "__main__":
    load_db()
    log(f"ouvindo na porta {PORT}, limiar={THRESHOLD}")
    HTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
