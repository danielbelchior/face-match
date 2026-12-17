#!/usr/bin/env python3
"""
face-match: microserviço de reconhecimento facial para a campainha.
Detecção: OpenCV YuNet | Reconhecimento: OpenCV SFace (ONNX, só CPU, não precisa de AVX2).

Interface web em  http://<host>:<porta>/

API (o corpo é a imagem JPEG/PNG crua, ex.: curl --data-binary @foto.jpg):
  POST   /reconhecer                          -> {"nomes": [...], "desconhecidos": N, "anuncio": "...",
                                                  "rostos": [...], "ms": N}  (um nome por rosto, todos os rostos)
  POST   /cadastrar?nome=Luiza                -> guarda a foto em faces/Luiza/ e adiciona ao banco
  GET    /pessoas                             -> {"Luiza": 4, ...}
  POST   /recarregar                          -> relê a pasta faces/
  GET    /api/estado                          -> pessoas, fotos, desconhecidos, config
  GET    /api/log?tipo=match|todos&n=100      -> últimas requisições
  GET    /api/rostos?caminho=<rel>            -> detecta e reconhece os rostos de uma foto guardada
  POST   /api/atribuir?origem=<rel>&nome=X[&caixa=x,y,w,h]
                                              -> cadastra o rosto da caixa (ou o maior) de desconhecidos/ ou historico/
  POST   /api/importar?nome=X                 -> recebe uma foto para importação (ex.: do Google Photos)
  POST   /api/importar/processar?nome=X&max=10
                                              -> acha o rosto que se repete nas fotos recebidas e cadastra os melhores recortes
  DELETE /api/foto?caminho=<rel>              -> apaga uma foto (faces/, desconhecidos/ ou historico/)
  GET    /img/<rel>?w=200                     -> imagem (miniatura opcional)

Variáveis de ambiente:
  FACE_DIR           pasta base (default: pasta do script)
  FACE_PORT          porta HTTP (default: 8099)
  FACE_THRESHOLD     similaridade mínima, cosseno 0..1 (default: 0.40)
  FACE_API_KEY       se definida, exige o header X-API-Key (ou o cookie face_key, usado pela UI)
  FACE_KEEP_UNKNOWN  fotos com rostos desconhecidos guardadas (default: 200, 0 desliga)
  FACE_KEEP_HISTORY  snapshots de todas as requisições /reconhecer guardados (default: 100, 0 desliga)
"""
import collections
import hmac
import json
import mimetypes
import os
import re
import shutil
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import numpy as np

APP_DIR = Path(__file__).resolve().parent
BASE = Path(os.environ.get("FACE_DIR", APP_DIR))
MODELS = BASE / "models"
FACES = BASE / "faces"
UNKNOWN = BASE / "desconhecidos"
HISTORY = BASE / "historico"
IMPORT = BASE / "importar"
LOG_FILE = BASE / "log.jsonl"
UI_FILE = APP_DIR / "ui.html"
DET_MODEL = MODELS / "face_detection_yunet_2023mar.onnx"
REC_MODEL = MODELS / "face_recognition_sface_2021dec.onnx"

THRESHOLD = float(os.environ.get("FACE_THRESHOLD", "0.40"))
PORT = int(os.environ.get("FACE_PORT", "8099"))
API_KEY = os.environ.get("FACE_API_KEY", "")
KEEP_UNKNOWN = int(os.environ.get("FACE_KEEP_UNKNOWN", "200"))
KEEP_HISTORY = int(os.environ.get("FACE_KEEP_HISTORY", "100"))
LOG_SIZE = 500
MAX_SIDE = 1280          # reduz snapshots grandes para ganhar velocidade
MAX_BODY = 15 * 1024**2  # 15 MB
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")
NAME_RE = re.compile(r"^[\w\- ]{1,40}$", re.UNICODE)
FILE_RE = re.compile(r"^[\w\-]+\.(jpg|jpeg|png|webp)$", re.IGNORECASE)
AREAS = {"faces": FACES, "desconhecidos": UNKNOWN, "historico": HISTORY}
START = time.time()

detector = cv2.FaceDetectorYN.create(str(DET_MODEL), "", (320, 320), 0.8, 0.3, 5000)
recognizer = cv2.FaceRecognizerSF.create(str(REC_MODEL), "")
db: dict[str, dict[str, np.ndarray]] = {}  # nome -> {arquivo: embedding normalizado}
lock = threading.RLock()                    # modelos e banco não são thread-safe
events: collections.deque = collections.deque(maxlen=LOG_SIZE)


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


# ---------------------------------------------------------------- imagens / modelos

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
    with lock:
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


# ---------------------------------------------------------------- banco de rostos

def load_db():
    new_db = {}
    FACES.mkdir(parents=True, exist_ok=True)
    for person_dir in sorted(p for p in FACES.iterdir() if p.is_dir()):
        embs = {}
        for photo in sorted(person_dir.iterdir()):
            if photo.suffix.lower() not in IMG_EXT:
                continue
            try:
                emb = largest_face_embedding(decode(photo.read_bytes()))
            except ValueError:
                emb = None
            if emb is None:
                log(f"aviso: nenhum rosto em {photo}")
                continue
            embs[photo.name] = emb
        if embs:
            new_db[person_dir.name] = embs
    with lock:
        db.clear()
        db.update(new_db)
    log(f"banco carregado: {counts()}")


def counts():
    return {k: len(v) for k, v in db.items()}


def recognize(img: np.ndarray):
    """Reconhece todos os rostos. Cada nome é dado a no máximo um rosto (o mais parecido)."""
    found = faces_with_embeddings(img)
    with lock:
        stacked = {n: np.stack(list(e.values())) for n, e in db.items() if e}
    names = list(stacked)
    # similaridade de cada rosto com cada pessoa (máximo entre as fotos da pessoa)
    sims = np.array([[float(np.max(stacked[n] @ emb)) for n in names] for _, emb in found]) \
        if names and found else np.zeros((len(found), 0))
    # atribuição gulosa: pares (rosto, pessoa) do mais parecido para o menos, sem repetir
    assigned: dict[int, str] = {}
    used: set[str] = set()
    for fi, ni in sorted(np.ndindex(sims.shape), key=lambda ij: -sims[ij]):
        if sims[fi, ni] < THRESHOLD:
            break
        if fi in assigned or names[ni] in used:
            continue
        assigned[fi] = names[ni]
        used.add(names[ni])
    results = []
    for fi, (f, _) in enumerate(found):
        best_i = int(np.argmax(sims[fi])) if names else None
        x, y, w, h = (int(v) for v in f[:4])
        results.append({
            "nome": assigned.get(fi),
            "melhor_candidato": names[best_i] if best_i is not None else None,
            "similaridade": round(float(sims[fi, best_i]), 3) if best_i is not None else -1.0,
            "score_deteccao": round(float(f[14]), 3),
            "caixa": [x, y, w, h],
        })
    results.sort(key=lambda r: r["caixa"][0])  # da esquerda para a direita
    return results


def spoken_names(names: list[str]) -> list[str]:
    """Primeiro nome para falar ('Sílvia Almeida' -> 'Sílvia'); nome completo se o primeiro se repetir."""
    first = [n.split()[0] for n in names]
    return [f if first.count(f) == 1 else n for f, n in zip(first, names)]


def announcement(names: list[str], unknown: int) -> str:
    """'Daniel, Luiza e mais uma pessoa estão na porta.' — vazio se ninguém for reconhecido.
    Os nomes cadastrados podem ser completos; o anúncio usa só o primeiro nome."""
    if not names:
        return ""
    parts = spoken_names(names)
    if unknown == 1:
        parts.append("mais uma pessoa")
    elif unknown > 1:
        parts.append(f"mais {unknown} pessoas")
    text = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " e " + parts[-1]
    total = len(names) + unknown
    return f"{text} {'está' if total == 1 else 'estão'} na porta."


def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def add_face(name: str, img: np.ndarray, box) -> int:
    """Cadastra o rosto da foto que está na caixa indicada, guardando um recorte com margem."""
    if not NAME_RE.match(name):
        raise ValueError("nome inválido (letras, números, espaço, - e _; até 40)")
    found = faces_with_embeddings(img)
    if not found:
        raise ValueError("nenhum rosto encontrado na foto")
    f, emb = max(found, key=lambda fe: _iou(fe[0][:4], box))
    if _iou(f[:4], box) < 0.3:
        raise ValueError("não achei um rosto nessa posição")
    x, y, w, h = (float(v) for v in f[:4])
    H, W = img.shape[:2]
    m = 0.6  # margem para o detector reencontrar o rosto ao recarregar
    x0, y0 = max(0, int(x - w * m)), max(0, int(y - h * m))
    x1, y1 = min(W, int(x + w * (1 + m))), min(H, int(y + h * (1 + m)))
    crop = img[y0:y1, x0:x1]
    if crop.shape[1] < 160:  # rostos pequenos: amplia o recorte para o detector
        s = 160 / crop.shape[1]
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise ValueError("falha ao gravar o recorte")
    person_dir = FACES / name
    person_dir.mkdir(parents=True, exist_ok=True)
    fname = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}.jpg"
    (person_dir / fname).write_bytes(buf.tobytes())
    with lock:
        db.setdefault(name, {})[fname] = emb
        return len(db[name])


def import_store(name: str, data: bytes) -> int:
    """Guarda uma foto recebida para importação em importar/<nome>/. Retorna quantas já chegaram."""
    if not NAME_RE.match(name):
        raise ValueError("nome inválido (letras, números, espaço, - e _; até 40)")
    img = decode(data)
    folder = IMPORT / name
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / f"{uuid.uuid4().hex[:10]}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return len(list(folder.glob("*.jpg")))


def import_process(name: str, keep: int = 10, min_sim: float = 0.45) -> dict:
    """Escolhe, em cada foto importada, o rosto da pessoa e cadastra os `keep` melhores recortes.

    O rosto da pessoa é o que se repete entre as fotos: se ela já está cadastrada, usa as fotos
    dela como referência; senão, usa o rosto que aparece parecido no maior número de fotos.
    Fotos em que o rosto não bate, ou em que dois rostos batem quase igual, são descartadas."""
    folder = IMPORT / name
    if not NAME_RE.match(name) or not folder.is_dir():
        raise ValueError("nada para importar com esse nome")
    items = []  # (img, [(face, emb), ...])
    for p in sorted(folder.glob("*.jpg")):
        img = cv2.imread(str(p))
        if img is None:
            continue
        faces = [(f, e) for f, e in faces_with_embeddings(img) if min(f[2], f[3]) >= 40]
        if faces:
            items.append((img, faces))
    total_fotos = len(list(folder.glob("*.jpg")))
    try:
        if not items:
            raise ValueError("nenhum rosto encontrado nas fotos")
        with lock:
            known = list(db.get(name, {}).values())
        if known:
            centroid = np.mean(known, axis=0)
            origem = "cadastro existente"
        else:
            all_faces = [(i, e) for i, (_, fs) in enumerate(items) for _, e in fs]
            best, support = None, -1
            for i, e in all_faces:
                s = len({j for j, e2 in all_faces if j != i and float(e @ e2) > min_sim})
                if s > support:
                    best, support = e, s
            if support < 2:
                raise ValueError("não achei um rosto que se repita em pelo menos 3 fotos")
            matches = []
            for _, fs in items:
                sims = [float(e @ best) for _, e in fs]
                if max(sims) > min_sim:
                    matches.append(fs[int(np.argmax(sims))][1])
            centroid = np.mean(matches, axis=0)
            origem = f"rosto que se repete em {support + 1} fotos"
        centroid = centroid / (np.linalg.norm(centroid) + 1e-9)
        chosen = []
        for img, fs in items:
            sims = sorted(((float(e @ centroid), k) for k, (_, e) in enumerate(fs)), reverse=True)
            s, k = sims[0]
            if s < min_sim or (len(sims) > 1 and sims[1][0] > s - 0.08):
                continue  # não é a pessoa, ou ambíguo
            chosen.append((s, img, [float(v) for v in fs[k][0][:4]]))
        chosen.sort(key=lambda c: -c[0])
        saved = 0
        for _, img, box in chosen[:keep]:
            add_face(name, img, box)
            saved += 1
        return {"nome": name, "fotos": total_fotos, "com_rosto": len(items), "aceitas": len(chosen),
                "salvas": saved, "referencia": origem}
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def add_photo(name: str, data: bytes, src_name: str | None = None) -> int:
    """Valida, grava em faces/<nome>/ e adiciona ao banco. Retorna o total de fotos da pessoa."""
    if not NAME_RE.match(name):
        raise ValueError("nome inválido (letras, números, espaço, - e _; até 40)")
    emb = largest_face_embedding(decode(data))
    if emb is None:
        raise ValueError("nenhum rosto encontrado na foto")
    person_dir = FACES / name
    person_dir.mkdir(parents=True, exist_ok=True)
    fname = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}.jpg"
    (person_dir / fname).write_bytes(data)
    with lock:
        db.setdefault(name, {})[fname] = emb
        return len(db[name])


# ---------------------------------------------------------------- arquivos

def resolve_rel(rel: str) -> Path | None:
    """'faces/Luiza/x.jpg', 'desconhecidos/x.jpg' ou 'historico/x.jpg' -> Path seguro, ou None."""
    parts = unquote(rel).strip("/").split("/")
    if not parts or parts[0] not in AREAS:
        return None
    area = parts[0]
    if area == "faces":
        if len(parts) != 3 or not NAME_RE.match(parts[1]) or not FILE_RE.match(parts[2]):
            return None
    elif len(parts) != 2 or not FILE_RE.match(parts[1]):
        return None
    root = AREAS[area].resolve()
    path = (AREAS[area] / Path(*parts[1:])).resolve()
    return path if root in path.parents else None


def save_capped(folder: Path, img: np.ndarray, keep: int) -> str | None:
    if keep <= 0:
        return None
    folder.mkdir(parents=True, exist_ok=True)
    fname = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}.jpg"
    cv2.imwrite(str(folder / fname), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    for p in sorted(folder.glob("*.jpg"))[:-keep]:
        p.unlink(missing_ok=True)
    return fname


def list_images(folder: Path):
    if not folder.is_dir():
        return []
    return sorted((p.name for p in folder.iterdir() if p.suffix.lower() in IMG_EXT), reverse=True)


def state():
    people = []
    if FACES.is_dir():
        for d in sorted((p for p in FACES.iterdir() if p.is_dir()), key=lambda p: p.name.lower()):
            ok = db.get(d.name, {})
            fotos = [{"arquivo": f, "caminho": f"faces/{d.name}/{f}", "rosto": f in ok}
                     for f in sorted(list_images(d))]
            people.append({"nome": d.name, "fotos": fotos, "validas": len(ok)})
    return {
        "pessoas": people,
        "desconhecidos": [f"desconhecidos/{f}" for f in list_images(UNKNOWN)],
        "config": {"limiar": THRESHOLD, "porta": PORT, "guardar_desconhecidos": KEEP_UNKNOWN,
                   "guardar_historico": KEEP_HISTORY, "auth": bool(API_KEY)},
        "uptime_s": int(time.time() - START),
        "requisicoes": len(events),
    }


# ---------------------------------------------------------------- log de eventos

def record_event(ev: dict):
    events.append(ev)
    try:
        with LOG_FILE.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(ev, ensure_ascii=False) + "\n")
    except OSError as e:
        log(f"aviso: não consegui gravar o log: {e}")


def load_events():
    if not LOG_FILE.exists():
        return
    lines = LOG_FILE.read_text(encoding="utf-8").splitlines()[-LOG_SIZE:]
    for line in lines:
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    LOG_FILE.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


# ---------------------------------------------------------------- HTTP

class Handler(BaseHTTPRequestHandler):
    server_version = "face-match"

    # -- utilitários
    def _send(self, code, payload):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)
        if getattr(self, "_evt", None) is not None:
            ev = {"ts": time.time(), "metodo": self.command, "rota": self._evt.pop("rota"),
                  "ip": self.client_address[0], "status": code,
                  "ms": int((time.perf_counter() - self._t0) * 1000), **self._evt}
            if code >= 400 and isinstance(payload, dict):
                ev["erro"] = payload.get("erro")
            self._evt = None
            record_event(ev)

    def _send_raw(self, code, data: bytes, ctype: str, cache: str = "no-store"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(data)

    def _key(self) -> str:
        if self.headers.get("X-API-Key"):
            return self.headers["X-API-Key"]
        cookie = self.headers.get("Cookie", "")
        for part in cookie.split(";"):
            k, _, v = part.strip().partition("=")
            if k == "face_key":
                return unquote(v)
        return ""

    def _authorized(self):
        if API_KEY and not hmac.compare_digest(self._key().encode(), API_KEY.encode()):
            self._send(401, {"erro": "API key inválida"})
            return False
        return True

    def _body(self) -> bytes:
        n = int(self.headers.get("Content-Length", 0))
        if n <= 0 or n > MAX_BODY:
            raise ValueError("corpo vazio ou grande demais")
        return self.rfile.read(n)

    def _start(self, route, logged=True):
        self._t0 = time.perf_counter()
        self._evt = {"rota": route} if logged else None

    # -- GET
    def do_GET(self):
        url = urlparse(self.path)
        q = parse_qs(url.query)
        self._start(url.path, logged=False)

        if url.path in ("/", "/ui"):
            try:
                html = UI_FILE.read_bytes()
            except OSError:
                return self._send(500, {"erro": "ui.html não encontrado"})
            return self._send_raw(200, html, "text/html; charset=utf-8")

        if not self._authorized():
            return

        if url.path == "/pessoas":
            self._send(200, counts())
        elif url.path == "/api/estado":
            self._send(200, state())
        elif url.path == "/api/log":
            tipo = (q.get("tipo") or ["todos"])[0]
            n = max(1, min(LOG_SIZE, int((q.get("n") or ["150"])[0])))
            evs = [e for e in reversed(events) if tipo != "match" or e.get("rota") == "/reconhecer"]
            self._send(200, evs[:n])
        elif url.path == "/api/rostos":
            path = resolve_rel((q.get("caminho") or [""])[0])
            if path is None or not path.is_file():
                return self._send(404, {"erro": "foto não encontrada"})
            try:
                img = decode(path.read_bytes())
            except ValueError as e:
                return self._send(400, {"erro": str(e)})
            self._send(200, {"rostos": recognize(img), "tamanho": [img.shape[1], img.shape[0]]})
        elif url.path.startswith("/img/"):
            self._serve_img(url.path[5:], q)
        else:
            self._send(404, {"erro": "rota desconhecida"})

    def _serve_img(self, rel, q):
        path = resolve_rel(rel)
        if path is None or not path.is_file():
            return self._send(404, {"erro": "imagem não encontrada"})
        data = path.read_bytes()
        ctype = mimetypes.guess_type(path.name)[0] or "image/jpeg"
        w = int((q.get("w") or ["0"])[0] or 0)
        if w:
            w = max(32, min(1600, w))
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                h0, w0 = img.shape[:2]
                if w0 > w:
                    img = cv2.resize(img, (w, max(1, int(h0 * w / w0))), interpolation=cv2.INTER_AREA)
                ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    data, ctype = buf.tobytes(), "image/jpeg"
        self._send_raw(200, data, ctype, cache="private, max-age=86400")

    # -- POST
    def do_POST(self):
        url = urlparse(self.path)
        q = parse_qs(url.query)
        self._start(url.path)
        if not self._authorized():
            return
        try:
            if url.path == "/reconhecer":
                img = decode(self._body())
                faces = recognize(img)
                names = [f["nome"] for f in faces if f["nome"]]
                unknown = sum(1 for f in faces if f["nome"] is None)
                text = announcement(names, unknown)
                snap = save_capped(HISTORY, img, KEEP_HISTORY)
                if unknown:
                    save_capped(UNKNOWN, img, KEEP_UNKNOWN)
                ms = int((time.perf_counter() - self._t0) * 1000)
                log(f"reconhecer: {len(faces)} rosto(s), nomes={names}, desconhecidos={unknown}, {ms} ms")
                self._evt.update(nomes=names, rostos=faces, desconhecido=unknown > 0,
                                 imagem=f"historico/{snap}" if snap else None,
                                 tamanho=[img.shape[1], img.shape[0]])
                self._send(200, {"nomes": names, "desconhecidos": unknown, "anuncio": text,
                                 "rostos": faces, "ms": ms})

            elif url.path == "/cadastrar":
                name = (q.get("nome") or [""])[0].strip()
                total = add_photo(name, self._body())
                log(f"cadastrado: {name} ({total} fotos)")
                self._evt.update(nome=name)
                self._send(200, {"nome": name, "fotos": total})

            elif url.path == "/api/atribuir":
                name = (q.get("nome") or [""])[0].strip()
                origem = (q.get("origem") or [""])[0]
                caixa = (q.get("caixa") or [""])[0]
                src = resolve_rel(origem)
                if src is None or not src.is_file() or origem.startswith("faces/"):
                    raise ValueError("origem inválida")
                if caixa:
                    try:
                        box = [float(v) for v in caixa.split(",")]
                        assert len(box) == 4
                    except (ValueError, AssertionError):
                        raise ValueError("caixa inválida (use x,y,w,h)")
                    total = add_face(name, decode(src.read_bytes()), box)
                else:
                    total = add_photo(name, src.read_bytes())  # foto inteira, rosto maior
                log(f"atribuído: {origem} [{caixa or 'maior rosto'}] -> {name} ({total} fotos)")
                self._evt.update(nome=name, origem=origem, caixa=caixa or None)
                self._send(200, {"nome": name, "fotos": total})

            elif url.path == "/api/importar":
                self._evt = None  # uma entrada por foto encheria o log; o processamento é registrado
                name = (q.get("nome") or [""])[0].strip()
                self._send(200, {"nome": name, "recebidas": import_store(name, self._body())})

            elif url.path == "/api/importar/processar":
                name = (q.get("nome") or [""])[0].strip()
                keep = max(1, min(30, int((q.get("max") or ["10"])[0])))
                res = import_process(name, keep)
                log(f"importado: {res}")
                self._evt.update(nome=name, importacao=res)
                self._send(200, res)

            elif url.path == "/recarregar":
                load_db()
                self._evt.update(pessoas=counts())
                self._send(200, counts())

            else:
                self._send(404, {"erro": "rota desconhecida"})
        except ValueError as e:
            self._send(400, {"erro": str(e)})

    # -- DELETE
    def do_DELETE(self):
        url = urlparse(self.path)
        q = parse_qs(url.query)
        self._start(url.path)
        if not self._authorized():
            return
        if url.path != "/api/foto":
            return self._send(404, {"erro": "rota desconhecida"})
        rel = (q.get("caminho") or [""])[0]
        path = resolve_rel(rel)
        if path is None or not path.is_file():
            return self._send(404, {"erro": "foto não encontrada"})
        path.unlink()
        if rel.startswith("faces/"):
            name = path.parent.name
            with lock:
                db.get(name, {}).pop(path.name, None)
                if not db.get(name):
                    db.pop(name, None)
            if not any(path.parent.iterdir()):
                shutil.rmtree(path.parent, ignore_errors=True)
        log(f"apagado: {rel}")
        self._evt.update(caminho=rel)
        self._send(200, {"apagado": rel})

    def log_message(self, *args):
        pass  # o log próprio já basta


if __name__ == "__main__":
    for d in AREAS.values():
        d.mkdir(parents=True, exist_ok=True)
    load_events()
    load_db()
    log(f"ouvindo na porta {PORT}, limiar={THRESHOLD}, UI em http://0.0.0.0:{PORT}/")
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
