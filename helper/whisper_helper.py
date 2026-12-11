"""Benglish Whisper helper: English speech typing for https://pradip898.github.io/benglish/, run on this Mac.

Whisper large-v3-turbo (the copy Superwhisper already downloaded) on the Mac GPU with MLX.
Nothing runs until the site needs it: macOS (launchd) holds port 47821 and starts this program on the first
connection; it loads the model, answers, and quits after 5 minutes without use or when you leave the site. See install.sh.

  GET  /health                 -> {"ok": true, "ready": bool}   (also starts loading the model)
  POST /transcribe?prompt=...  body: 16 kHz mono 16-bit PCM      -> {"text": "...", "ms": 123}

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
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

PORT = 47821
IDLE_EXIT = 300                     # seconds without use before quitting (frees ~2 GB)
GGML = os.path.expanduser("~/Library/Application Support/superwhisper/ggml-large-v3-turbo.bin")
TOKENIZER = (glob.glob("/Volumes/pradip_SSD/tools_for_AI/tool_data/whisper_models/models--Systran--faster-whisper-small"
                       "/snapshots/*/tokenizer.json") or [None])[0]
ORIGINS = {"https://pradip898.github.io", "http://127.0.0.1:8765", "http://localhost:8765"}
HPARAMS = ["n_vocab", "n_audio_ctx", "n_audio_state", "n_audio_head", "n_audio_layer",
           "n_text_ctx", "n_text_state", "n_text_head", "n_text_layer", "n_mels", "ftype"]
# what Whisper says over near-silence; dropped when nothing else was heard
GHOSTS = {"you", "thank you", "thank you.", "thanks for watching!", "thanks for watching.", "bye.", "bye", "."}

state = SimpleNamespace(model=None, error=None, last=time.time(), lock=threading.Lock(), loading=False)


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


def ensure_loading():
    with state.lock:
        if state.model or state.loading:
            return
        state.loading = True

    def go():
        t0 = time.time()
        try:
            state.model = load_model()
            log(f"model ready in {time.time() - t0:.1f}s")
        except Exception as e:                       # noqa: BLE001 - reported to the page
            state.error = f"{type(e).__name__}: {e}"
            log("model failed:", state.error)
        state.loading = False
    threading.Thread(target=go, daemon=True).start()


def transcribe(pcm, prompt):
    import numpy as np
    audio = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0
    if audio.size < 1600 or float(np.sqrt(np.mean(audio ** 2))) < 0.002:
        return ""
    ensure_loading()
    while state.loading:
        time.sleep(0.05)
    if not state.model:
        raise RuntimeError(state.error or "model not loaded")
    # no initial_prompt: given earlier text, Whisper repeats it over and over on noise or breathing
    with state.lock:
        res = state.model.generate(audio, language="en", temperature=0.0, condition_on_previous_text=False,
                                   initial_prompt=None, verbose=None)
    keep = [s["text"].strip() for s in res.segments
            if s["text"].strip() and not (s.get("no_speech_prob", 0) > 0.6 and s.get("avg_logprob", 0) < -0.8)]
    text = " ".join(keep).strip()
    # over pauses Whisper likes to write Chinese-style marks ("\u3002"); this is English only
    text = re.sub(r"\s+", " ", re.sub("[\u3001\u3002\uff0c\uff0e\uff01\uff1f\uff61]+", " ", text)).strip()
    return "" if text.lower() in GHOSTS or not re.search(r"[A-Za-z0-9]", text) else text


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
        state.last = time.time()
        u = urlparse(self.path)
        if u.path == "/quit" and self.headers.get("Origin") in ORIGINS:   # the site was closed
            state.last = time.time() - IDLE_EXIT + 20                    # a reload or another tab can still use it
            return self.reply(200, {"ok": True})
        if u.path != "/transcribe":
            return self.reply(404, {"error": "not found"})
        pcm = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        prompt = (parse_qs(u.query).get("prompt") or [""])[0][-300:]
        t0 = time.time()
        try:
            text = transcribe(pcm, prompt)
        except Exception as e:                       # noqa: BLE001
            return self.reply(500, {"error": str(e)})
        state.last = time.time()
        self.reply(200, {"text": text, "ms": int((time.time() - t0) * 1000)})

    def log_message(self, *a):
        pass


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
    sock = launchd_socket()
    if sock:
        srv = HTTPServer(("127.0.0.1", PORT), Handler, bind_and_activate=False)
        srv.socket = sock
        log("started by launchd")
    else:
        srv = HTTPServer(("127.0.0.1", PORT), Handler)
        log(f"listening on 127.0.0.1:{PORT}")

    def idle():
        while True:
            time.sleep(15)
            if time.time() - state.last > IDLE_EXIT and not state.loading:
                log("idle: quitting")
                os._exit(0)
    threading.Thread(target=idle, daemon=True).start()
    srv.serve_forever()


if __name__ == "__main__":
    main()
