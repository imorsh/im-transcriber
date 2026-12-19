"""Meeting summarisation with a local llama.cpp model (GGUF, CPU).

The app starts ``llama-server`` on demand, feeds the transcript through a
map-reduce chain (chunk notes -> final protocol) and shuts the server down.
No cloud, no API keys.
"""
from __future__ import annotations

import json
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from . import paths

CHUNK_CHARS = 7000          # ~4k tokens of Russian text
MAP_TOKENS = 350
FINAL_TOKENS = 900
SERVER_START_TIMEOUT = 180

SYSTEM_PROMPT = (
    "Ты — аккуратный ассистент, который готовит протокол рабочей встречи на русском языке. "
    "Ты опираешься только на расшифровку, ничего не выдумываешь. "
    "Если в разговоре не было решений или задач — не придумывай их."
)

FINAL_TEMPLATE = """Ниже — расшифровка рабочей встречи{meta}.
{body}

Составь итоговое резюме встречи в формате Markdown строго по такой структуре
(разделы без содержания пропускай):

## Краткое резюме
3–6 предложений: о чём была встреча и чем закончилась.

## Ключевые темы
- тема — 1 строка пояснения

## Решения
- только то, что явно решили или утвердили

## Задачи
- [ ] задача — ответственный (если назван) — срок (если назван)

## Открытые вопросы
- что осталось нерешённым

Жёсткие правила:
1. Используй только факты из расшифровки. Ничего не додумывай.
2. Не пиши, что вопрос «решён» или «устранён», если об этом не сказано прямо.
3. Задачи и сроки указывай только явно порученные; не переноси обсуждение в задачи.
4. Глаголы употребляй в том времени, в котором они были: «поручили подготовить», а не «подготовил».
5. В «Задачах» ответственный — тот, кому поручено. Если звучит обращение или просьба
   («подготовьте», «отправьте», «сделайте»), ответственный — тот, к кому обращаются, даже если
   поручение сформулировано как «подготовьте обоснование».
6. Пиши по-русски, кратко, без вступлений вроде «вот резюме»."""

MAP_TEMPLATE = """Ниже часть {idx} из {total} расшифровки рабочей встречи.
Составь краткий конспект этой части (5–10 пунктов): о чём говорили, что решили,
какие задачи и сроки назвали, кто участвовал. Только факты из текста, без выводов.

{body}"""


class SummaryError(RuntimeError):
    pass


def _free_port(start: int = 8123) -> int:
    for port in range(start, start + 30):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise SummaryError("нет свободного порта для llama-server")


def _strip_markdown_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    return text.strip()


class Summarizer:
    def __init__(self, model_path: str | Path | None = None,
                 server_exe: str | Path | None = None,
                 threads: int = 5, ctx: int = 8192, max_tokens: int = FINAL_TOKENS,
                 port: int | None = None,
                 on_status: Callable[[str], None] | None = None):
        cfg = paths.load_config()
        self.model_path = Path(model_path or cfg.get("summary_model")
                               or (paths.MODELS_DIR / "llm" / "qwen2.5-3b-instruct-q4_k_m.gguf"))
        if not self.model_path.is_absolute():
            self.model_path = paths.ROOT / self.model_path
        exe = server_exe or cfg.get("llama_server") or (paths.VENDOR_DIR / "llama" / "llama-server.exe")
        self.server_exe = Path(exe)
        if not self.server_exe.is_absolute():
            self.server_exe = paths.ROOT / self.server_exe
        self.threads = max(1, int(threads))
        self.ctx = int(ctx)
        self.gpu_layers = int(cfg.get("llm_gpu_layers", 0) or 0)
        self.max_tokens = int(max_tokens)
        self.port = port
        self.on_status = on_status or (lambda _m: None)
        self._proc: subprocess.Popen | None = None
        self._port: int | None = None
        self._log_path = paths.LOGS_DIR / "llama_server.log"

    # ------------------------------------------------------------------ ready
    def available(self) -> bool:
        return self.server_exe.exists() and self.model_path.exists()

    # ---------------------------------------------------------------- server
    def _start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if not self.available():
            raise SummaryError(
                f"суммаризатор не установлен: нет {self.server_exe} или {self.model_path}")
        paths.LOGS_DIR.mkdir(parents=True, exist_ok=True)
        self._port = self.port or _free_port()
        cmd = [
            str(self.server_exe),
            "-m", str(self.model_path),
            "-c", str(self.ctx),
            "-t", str(self.threads),
            "-ngl", str(self.gpu_layers),
            "--host", "127.0.0.1",
            "--port", str(self._port),
        ]
        self.on_status(f"Запускаю локальную LLM (порт {self._port}"
                       f"{', слоёв на GPU: %d' % self.gpu_layers if self.gpu_layers else ', CPU'})…")
        try:
            paths.LOGS_DIR.mkdir(parents=True, exist_ok=True)
            log = open(self._log_path, "ab")
        except Exception:
            log = open("nul", "wb")
        self._proc = subprocess.Popen(
            cmd, cwd=str(self.server_exe.parent),
            stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        deadline = time.time() + SERVER_START_TIMEOUT
        while time.time() < deadline:
            if self._proc.poll() is not None:
                raise SummaryError(f"llama-server завершился с кодом {self._proc.returncode}; "
                                   f"см. {self._log_path}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self._port}/health", timeout=3) as r:
                    if r.status == 200:
                        self.on_status("LLM готова")
                        return
            except Exception:
                time.sleep(1.0)
        raise SummaryError("llama-server не запустился за отведённое время")

    def stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=10)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    # ------------------------------------------------------------------- HTTP
    def _complete(self, prompt: str, max_tokens: int, temperature: float = 0.3) -> str:
        self._start()
        payload = {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": temperature,
            "top_p": 0.9,
            "repeat_penalty": 1.05,
            "stop": ["<|im_end|>", "<|endoftext|>"],
            "stream": False,
            "cache_prompt": True,
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{self._port}/completion",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                data = json.load(r)
        except Exception as e:  # noqa: BLE001
            raise SummaryError(f"ошибка LLM: {type(e).__name__}: {e}") from e
        return _strip_markdown_fence(str(data.get("content", "")))

    @staticmethod
    def _chat_prompt(system: str, user: str) -> str:
        return (f"<|im_start|>system\n{system}<|im_end|>\n"
                f"<|im_start|>user\n{user}<|im_end|>\n"
                f"<|im_start|>assistant\n")

    # ------------------------------------------------------------- summarize
    def summarize(self, transcript_lines: list[str], meta: dict | None = None) -> str:
        """Build a summary from transcript lines (already formatted with speakers)."""
        body = "\n".join(transcript_lines).strip()
        if not body:
            raise SummaryError("пустой транскрипт")
        meta = meta or {}
        chunks = self._split(body)
        try:
            if len(chunks) <= 1:
                return self._complete(
                    self._chat_prompt(SYSTEM_PROMPT, FINAL_TEMPLATE.format(
                        meta=self._meta_line(meta), body=body)), self.max_tokens)
            notes: list[str] = []
            for i, chunk in enumerate(chunks, 1):
                self.on_status(f"Резюме: часть {i}/{len(chunks)}…")
                notes.append(self._complete(
                    self._chat_prompt(SYSTEM_PROMPT, MAP_TEMPLATE.format(
                        idx=i, total=len(chunks), body=chunk)), MAP_TOKENS))
            combined = "\n\n".join(f"### Часть {i}\n{n}" for i, n in enumerate(notes, 1))
            self.on_status("Резюме: собираю итог…")
            return self._complete(
                self._chat_prompt(SYSTEM_PROMPT, FINAL_TEMPLATE.format(
                    meta=self._meta_line(meta), body=combined)), self.max_tokens)
        finally:
            self.stop()

    @staticmethod
    def _meta_line(meta: dict) -> str:
        parts = []
        duration = float(meta.get("duration") or 0)
        if duration >= 120:
            parts.append(f"длительность ~{int(duration // 60)} мин")
        elif duration > 0:
            parts.append(f"длительность ~{int(duration)} с")
        if meta.get("speakers"):
            parts.append(f"участников: {len(meta['speakers'])}")
        return (": " + ", ".join(parts)) if parts else ""

    @staticmethod
    def _split(body: str, limit: int = CHUNK_CHARS) -> list[str]:
        if len(body) <= limit:
            return [body]
        lines = body.splitlines()
        chunks: list[str] = []
        current: list[str] = []
        size = 0
        for line in lines:
            if size + len(line) > limit and current:
                chunks.append("\n".join(current))
                current, size = [], 0
            current.append(line)
            size += len(line) + 1
        if current:
            chunks.append("\n".join(current))
        return chunks


# ------------------------------------------------------------------ docx/md
def write_summary_md(summary: str, out_base: Path, meta: dict | None = None) -> Path:
    path = out_base.with_suffix(".summary.md")
    header = ""
    if meta and meta.get("file"):
        header = f"# Резюме встречи: {Path(str(meta['file'])).stem}\n\n"
    path.write_text(header + summary.strip() + "\n", encoding="utf-8")
    return path
