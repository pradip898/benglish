"""Benglish Whisper helper: live English speech typing for https://pradip898.github.io/benglish/, on this Mac.

The page streams the microphone here (POST /feed every quarter second). This program finds where you speak and
pause with Silero VAD, reads what you're saying with Whisper large-v3-turbo (the copy Superwhisper downloaded) on
the Mac GPU, and hands back the words: a provisional reading while you speak, the final punctuated sentence once
you pause. Nothing is ever written for sound that isn't speech.

Nothing runs until the site needs it: macOS (launchd, see install.sh) holds port 47821 and starts this program on
the first connection. It quits after 5 minutes without use, or about 20 seconds after you leave the site.

  GET  /health                      -> {"ok": true, "ready": bool}   (also starts loading the model)
  POST /feed?s=ID&ack=N[&cut=1][&end=1]   body: 16 kHz mono 16-bit PCM
       -> {"ready", "boot", "finals": [{"id", "u", "text"}], "interim": {"u", "text"} | null, "pending": bool}
  POST /quit                        (the site was closed)

Run by hand for testing:  /Volumes/pradip_SSD/tools_for_AI/.venv_mlx/bin/python -I whisper_helper.py
"""
import ctypes
import glob
import json
import mmap
import os
import re
import socket
import struct
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import numpy as np

PORT = int(os.environ.get("BENGLISH_PORT", 47821))
IDLE_EXIT = 300                     # seconds without use before quitting (frees ~2 GB)
GGML = os.path.expanduser("~/Library/Application Support/superwhisper/ggml-large-v3-turbo.bin")
TOKENIZER = (glob.glob("/Volumes/pradip_SSD/tools_for_AI/tool_data/whisper_models/models--Systran--faster-whisper-small"
                       "/snapshots/*/tokenizer.json") or [None])[0]
ANALYSIS = "/Volumes/pradip_SSD/tools_for_AI/.venv_analysis/lib/python3.12/site-packages"   # has onnxruntime
SILERO = ANALYSIS + "/faster_whisper/assets/silero_vad_v6.onnx"
ORIGINS = {"https://pradip898.github.io", "http://127.0.0.1:8765", "http://localhost:8765"}
HPARAMS = ["n_vocab", "n_audio_ctx", "n_audio_state", "n_audio_head", "n_audio_layer",
           "n_text_ctx", "n_text_state", "n_text_head", "n_text_layer", "n_mels", "ftype"]
# what Whisper writes over breathing or room noise
GHOSTS = {"you", "thank you", "thanks", "thank you very much", "thanks for watching", "thank you for watching",
          "please subscribe", "bye", "bye bye", "okay", "ok", "so", "oh", "uh", "um", "hmm", "mm", "i'm sorry",
          "the end", "you know", "yeah", "i", "a", "and"}

# VAD: Silero gives a speech probability for every 32 ms (512 samples)
FRAME = 512
START_FRAMES = 3                    # ~100 ms of speech starts a sentence
END_FRAMES = 22                     # ~700 ms of quiet ends it
MIN_VOICED = 8                      # under ~250 ms of real speech: a cough or click, ignored
MAX_FRAMES = 625                    # 20 s: a very long sentence is cut here
PRE_FRAMES = 10                     # keep ~320 ms before speech starts

state = SimpleNamespace(model=None, vad=None, error=None, last=time.time(), lock=threading.Lock(), loading=False,
                        boot=str(int(time.time())), sessions={}, fid=0, wake=threading.Event())


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


# ---- loading the model straight from Superwhisper's whisper.cpp file -----------------------------------
def read_ggml(path):
    f = open(path, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    off = 4
    import numpy as np

    def ints(n):
        nonlocal off
        v = struct.unpack_from(f"<{n}i", mm, off)
        off += 4 * n
        return v

    assert struct.unpack_from("<I", mm, 0)[0] == 0x67676D6C, "not a ggml whisper file"
    hp = dict(zip(HPARAMS, ints(11)))
    n_mel, n_fft = ints(2)
    off += 4 * n_mel * n_fft
    (n_tok,) = ints(1)
    for _ in range(n_tok):
        (l,) = ints(1)
        off += l
    tensors = {}
    while off < len(mm):
        n_dims, name_len, ftype = ints(3)
        dims = ints(n_dims)
        name = bytes(mm[off:off + name_len]).decode()
        off += name_len
        assert ftype in (0, 1), f"{name}: quantized ggml not supported"
        dt = np.float32 if ftype == 0 else np.float16
        shape = tuple(reversed(dims))
        count = int(np.prod(shape))
        tensors[name] = np.frombuffer(mm, dtype=dt, count=count, offset=off).reshape(shape)
        off += count * np.dtype(dt).itemsize
    return hp, tensors


def load_model():
    import mlx.core as mx
    import numpy as np
    from mlx_audio.stt.models.whisper.whisper import Model, ModelDimensions
    from tokenizers import AddedToken, Tokenizer

    class Tok:
        """Whisper's tokenizer for mlx_audio; large-v3 adds <|yue|> (50358), so later ids move up by one."""
        def __init__(self, path):
            self.t = Tokenizer.from_file(path)
            self.t.add_special_tokens([AddedToken(f"<|{i * 0.02:.2f}|>", special=True, normalized=False)
                                       for i in range(1501)])
            self.eos_token_id = self.t.token_to_id("<|endoftext|>")
            self.unk_token_id = self.eos_token_id

        def _up(self, i):
            return i if i is None or i < 50358 else i + 1

        def encode(self, text, add_special_tokens=False):
            return [self._up(i) for i in self.t.encode(text, add_special_tokens=False).ids]

        def decode(self, ids, skip_special_tokens=False):
            return self.t.decode([i if i < 50358 else i - 1 for i in ids if i != 50358],
                                 skip_special_tokens=skip_special_tokens)

        def convert_tokens_to_ids(self, token):
            if token == "<|yue|>":
                return 50358
            i = self.t.token_to_id(token)
            return self.unk_token_id if i is None else self._up(i)

        def get_vocab(self):
            return self.t.get_vocab(with_added_tokens=True)

    hp, tensors = read_ggml(GGML)
    model = Model(ModelDimensions(**{k: hp[k] for k in HPARAMS if k != "ftype"}), dtype=mx.float16)
    weights = []
    for name, arr in tensors.items():
        if name == "encoder.positional_embedding":
            continue
        if name in ("encoder.conv1.bias", "encoder.conv2.bias"):
            arr = arr.reshape(-1)
        if name in ("encoder.conv1.weight", "encoder.conv2.weight"):
            arr = arr.transpose(0, 2, 1)
        name = name.replace(".mlp.0.", ".mlp1.").replace(".mlp.2.", ".mlp2.")
        weights.append((name, mx.array(np.ascontiguousarray(arr)).astype(mx.float16)))
    model.load_weights(weights, strict=True)
    mx.eval(model.parameters())
    model._processor = SimpleNamespace(tokenizer=Tok(TOKENIZER))
    model.generate(np.zeros(16000, np.float32), language="en", temperature=0.0, verbose=None)   # warm up
    return model



def load_vad():
    sys.path.append(ANALYSIS)
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.inter_op_num_threads = o.intra_op_num_threads = 1
    o.log_severity_level = 4
    return ort.InferenceSession(SILERO, providers=["CPUExecutionProvider"], sess_options=o)


# ---- cleaning what Whisper wrote ------------------------------------------------------------------------
def clean(text):
    text = re.sub("[、。，．！？｡]+", " ", text)       # Chinese-style marks
    text = re.sub(r"[^\x00-ɏ‘-”… ]+", " ", text)                   # other scripts
    text = re.sub(r"\b(.{3,}?)(?:[\s,.]+\1\b){2,}", r"\1", text, flags=re.I)          # "go go go", phrase loops
    out = []
    for sent in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text).strip()):
        key = re.sub(r"[^a-z0-9 ]", "", sent.lower()).strip()
        if not key or (out and key == re.sub(r"[^a-z0-9 ]", "", out[-1].lower()).strip()):
            continue                                                                   # a sentence said twice
        out.append(sent)
    text = " ".join(out).strip()
    if re.sub(r"[^a-z' ]", "", text.lower()).strip() in GHOSTS:
        return ""
    return text


def transcribe(audio, final):
    res = state.model.generate(
        audio, language="en", condition_on_previous_text=False, verbose=None,
        temperature=(0.0, 0.2, 0.4) if final else 0.0,          # retry when the reading loops or is unsure
        compression_ratio_threshold=2.4, logprob_threshold=-1.0, no_speech_threshold=0.6)
    keep = [s["text"].strip() for s in res.segments
            if s["text"].strip() and not (s.get("no_speech_prob", 0) > 0.6 and s.get("avg_logprob", 0) < -0.7)]
    text = clean(" ".join(keep))
    if final and re.search(r"[A-Za-z0-9]$", text) and len(text.split()) >= 3:
        text += "."                                    # Whisper sometimes leaves the last full stop off
    return text


# ---- one listening page ---------------------------------------------------------------------------------
class Session:
    def __init__(self):
        self.lock = threading.Lock()
        self.rest = np.zeros(0, np.float32)            # samples waiting for a full VAD frame
        self.h = np.zeros((1, 1, 128), np.float32)
        self.c = np.zeros((1, 1, 128), np.float32)
        self.ctx = np.zeros(64, np.float32)
        self.pre = deque(maxlen=PRE_FRAMES)
        self.speaking, self.run, self.voiced, self.quiet = False, 0, 0, 0
        self.frames, self.u, self.inter_at = [], 0, 0
        self.jobs = deque()                            # finished sentences waiting for their final reading
        self.finals = []                               # final readings not yet received by the page
        self.interim = None
        self.busy = False
        self.last = time.time()

    def feed(self, pcm):
        a = np.concatenate([self.rest, np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0])
        n = len(a) // FRAME * FRAME
        self.rest = a[n:]
        if not n:
            return
        b = a[:n].reshape(-1, FRAME)
        ctx = np.concatenate([self.ctx[None], b[:-1, -64:]])
        self.ctx = b[-1, -64:].copy()
        p, self.h, self.c = state.vad.run(None, {"input": np.concatenate([ctx, b], 1), "h": self.h, "c": self.c})
        for frame, prob in zip(b, p.reshape(-1)):
            self.step(frame, float(prob))

    def step(self, frame, prob):
        if not self.speaking:
            self.pre.append(frame)
            self.run = self.run + 1 if prob > 0.5 else 0
            if self.run >= START_FRAMES:
                self.speaking, self.frames, self.voiced, self.quiet = True, list(self.pre), self.run, 0
                self.u += 1
                self.inter_at = 0
                self.pre.clear()
            return
        self.frames.append(frame)
        if prob > 0.5:
            self.voiced += 1
            self.quiet = 0
        elif prob < 0.35:
            self.quiet += 1
        if self.quiet >= END_FRAMES or len(self.frames) >= MAX_FRAMES:
            self.close()

    def close(self):                                   # the sentence is over: queue its final reading
        if not self.speaking:
            return
        frames = self.frames[:len(self.frames) - max(0, self.quiet - 6)]          # keep ~200 ms of the pause
        audio = np.concatenate(frames) if self.voiced >= MIN_VOICED else None
        self.jobs.append((self.u, audio))
        self.speaking, self.frames, self.run, self.quiet = False, [], 0, 0
        self.interim = None
        state.wake.set()

    def reply(self, ack):
        self.finals = [f for f in self.finals if f["id"] > ack]
        return {"ok": True, "ready": bool(state.model), "boot": state.boot, "error": state.error,
                "finals": self.finals, "interim": self.interim,
                "pending": bool(self.speaking or self.jobs or self.busy)}


def worker():                                          # the only thread that touches the model
    try:
        t0 = time.time()
        state.vad = state.vad or load_vad()
        state.model = load_model()
        log(f"model ready in {time.time() - t0:.1f}s")
    except Exception as e:                             # noqa: BLE001 - reported to the page
        state.error = f"{type(e).__name__}: {e}"
        log("model failed:", state.error)
        return
    finally:
        state.loading = False
    while True:
        state.wake.wait(0.05)
        state.wake.clear()
        job = None
        for sid, s in list(state.sessions.items()):
            if time.time() - s.last > 60:
                state.sessions.pop(sid, None)
                continue
            with s.lock:
                if s.jobs:
                    u, audio = s.jobs.popleft()
                    job = (s, u, audio, True)
                    s.busy = True
                    break
        if not job:                                    # nobody has finished a sentence: refresh a provisional reading
            for s in list(state.sessions.values()):
                with s.lock:
                    n = len(s.frames)
                    if s.speaking and s.voiced >= START_FRAMES + 3 and n >= 19 and n - s.inter_at >= 12:
                        s.inter_at = n
                        job = (s, s.u, np.concatenate(s.frames), False)
                        break
        if not job:
            continue
        s, u, audio, final = job
        try:
            text = transcribe(audio, final) if audio is not None else ""
        except Exception as e:                         # noqa: BLE001
            log("transcribe failed:", e)
            text = ""
        with s.lock:
            if final:
                state.fid += 1
                s.finals.append({"id": state.fid, "u": u, "text": text})
                s.busy = False
            elif s.speaking and s.u == u:
                s.interim = {"u": u, "text": text}
        state.last = time.time()


def ensure_loading():
    with state.lock:
        if state.model or state.loading or state.error:
            return
        state.loading = True
    threading.Thread(target=worker, daemon=True).start()


# ---- HTTP -----------------------------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def cors(self):
        o = self.headers.get("Origin")
        if o in ORIGINS:
            self.send_header("Access-Control-Allow-Origin", o)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Private-Network", "true")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Max-Age", "86400")

    def reply(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.cors()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        state.last = time.time()
        if urlparse(self.path).path == "/health":
            ensure_loading()
            return self.reply(200, {"ok": True, "ready": bool(state.model), "error": state.error})
        self.reply(404, {"error": "not found"})

    def do_POST(self):
        u = urlparse(self.path)
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if u.path == "/quit" and self.headers.get("Origin") in ORIGINS:   # the site was closed
            state.last = time.time() - IDLE_EXIT + 20                    # a reload or another tab can still use it
            return self.reply(200, {"ok": True})
        if u.path != "/feed":
            return self.reply(404, {"error": "not found"})
        state.last = time.time()
        ensure_loading()
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        sid = q.get("s", "")[:40]
        if not sid:
            return self.reply(400, {"error": "no session"})
        s = state.sessions.get(sid) or state.sessions.setdefault(sid, Session())
        with s.lock:
            s.last = time.time()
            if body and state.vad:
                s.feed(body)
            if q.get("cut") or q.get("end"):
                s.close()
            out = s.reply(int(q.get("ack") or 0))
        if q.get("end") and not out["pending"] and not out["finals"]:
            state.sessions.pop(sid, None)
        self.reply(200, out)

    def log_message(self, *a):
        pass


class Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True


def launchd_socket():
    """The listening socket macOS opened for us (install.sh), or None when started by hand."""
    try:
        lib = ctypes.CDLL("/usr/lib/libSystem.dylib")
        fds = ctypes.POINTER(ctypes.c_int)()
        cnt = ctypes.c_size_t(0)
        if lib.launch_activate_socket(b"Listener", ctypes.byref(fds), ctypes.byref(cnt)) or not cnt.value:
            return None
        return socket.socket(fileno=fds[0])
    except Exception:                                # noqa: BLE001
        return None


def main():
    state.vad = load_vad()                            # small and quick: ready before the first audio arrives
    sock = launchd_socket()
    if sock:
        srv = Server(("127.0.0.1", PORT), Handler, bind_and_activate=False)
        srv.socket = sock
        log("started by launchd")
    else:
        srv = Server(("127.0.0.1", PORT), Handler)
        log(f"listening on 127.0.0.1:{PORT}")
    ensure_loading()

    def idle():
        while True:
            time.sleep(10)
            if time.time() - state.last > IDLE_EXIT and not state.loading:
                log("idle: quitting")
                os._exit(0)
    threading.Thread(target=idle, daemon=True).start()
    srv.serve_forever()


if __name__ == "__main__":
    main()
