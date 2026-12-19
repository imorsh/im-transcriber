"""Robust model downloader: chunked, resumable, hard-timeout HTTP(S) download from HuggingFace.

The network stack on this machine occasionally stalls TLS reads without honouring the
socket timeout, so every HTTP request runs in a short-lived child process that is killed
by a hard timeout. Chunks are 16 MB and the download resumes from the existing file size.

Usage:
    python -m app.model_downloader mobiuslabsgmbh/faster-whisper-large-v3-turbo large-v3-turbo
    python -m app.model_downloader Systran/faster-whisper-large-v3 large-v3
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

from . import paths

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) local-transcriber/1.0"
DEFAULT_FILES = ["config.json", "model.bin", "tokenizer.json", "vocabulary.json",
                 "preprocessor_config.json"]
CHUNK = 16 * 1024 * 1024
REQ_TIMEOUT = 25          # socket timeout inside the child
PROC_TIMEOUT = 90         # hard kill for a stuck child process

_HELPER = r"""
import sys, urllib.request
mode, url, info = sys.argv[1], sys.argv[2], sys.argv[3]
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) local-transcriber/1.0"}
if mode == "size":
    req = urllib.request.Request(url, headers=dict(UA, **{"Range": "bytes=0-0"}))
    with urllib.request.urlopen(req, timeout=25) as r:
        cr = r.headers.get("Content-Range", "")
        if "/" in cr:
            total = int(cr.rsplit("/", 1)[1])
        else:
            total = int(r.headers.get("Content-Length") or -1)
    open(info, "w", encoding="utf-8").write(str(total))
elif mode == "chunk":
    start = int(sys.argv[4]); end = int(sys.argv[5]); dest = sys.argv[6]
    req = urllib.request.Request(url, headers=dict(UA, **{"Range": "bytes=%d-%d" % (start, end)}))
    with urllib.request.urlopen(req, timeout=25) as r:
        if start > 0 and getattr(r, "status", 200) != 206:
            sys.exit(3)
        data = r.read()
    with open(dest, "ab") as f:
        f.write(data)
"""


class DownloadError(RuntimeError):
    pass


def _child(mode: str, url: str, info: str, start: int = 0, end: int = 0,
           dest: str = "", timeout: int = PROC_TIMEOUT) -> int:
    cmd = [sys.executable, "-c", _HELPER, mode, url, info, str(start), str(end), dest]
    try:
        res = subprocess.run(cmd, timeout=timeout, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
        return res.returncode
    except subprocess.TimeoutExpired:
        return 124


def _total_size(url: str, info: Path, tries: int = 12) -> int:
    last = "нет ответа"
    for i in range(tries):
        if info.exists():
            info.unlink(missing_ok=True)
        rc = _child("size", url, str(info), timeout=45)
        if rc == 0 and info.exists():
            try:
                return int(info.read_text(encoding="utf-8").strip())
            except Exception as e:  # noqa: BLE001
                last = f"{type(e).__name__}: {e}"
        else:
            last = f"код {rc}"
        time.sleep(min(2 * (i + 1), 15))
    raise DownloadError(f"сервер не отвечает ({last})")


def download_file(url: str, dest: Path, chunk: int = CHUNK, retries: int = 12,
                  on_progress: Callable[[int, int], None] | None = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    info = dest.parent / (dest.name + ".size")
    total = _total_size(url, info)
    if total > 0:
        (dest.parent / ".expected_size").write_text(str(total), encoding="utf-8")
    pos = dest.stat().st_size if dest.exists() else 0
    if total > 0 and pos == total:
        return dest
    if total > 0 and pos > total:
        dest.unlink(missing_ok=True)
        pos = 0

    fails = 0
    while total < 0 or pos < total:
        end = pos + chunk - 1 if total < 0 else min(pos + chunk - 1, total - 1)
        rc = _child("chunk", url, str(info), pos, end, str(dest))
        if rc == 3:  # server ignored Range -> start over
            dest.unlink(missing_ok=True)
            pos = 0
            total = _total_size(url, info)
            continue
        if rc == 0:
            new_pos = dest.stat().st_size
            if new_pos > pos:
                pos = new_pos
                fails = 0
                if on_progress:
                    on_progress(pos, total)
                continue
        fails += 1
        if fails > retries:
            raise DownloadError(f"не удалось скачать {dest.name} (остановился на {pos/1e6:.0f} МБ)")
        time.sleep(min(2 * fails, 12))
        if total < 0:
            total = _total_size(url, info)
    if total > 0 and pos < total:
        raise DownloadError(f"недокачано {dest.name}: {pos}/{total}")
    if on_progress:
        on_progress(pos, pos)
    return dest


def download_model(repo_id: str, name: str | None = None,
                   files: list[str] | None = None,
                   on_progress: Callable[[str, int, int], None] | None = None) -> Path:
    name = name or repo_id.split("/")[-1]
    dest_dir = paths.WHISPER_DIR / name
    files = files or DEFAULT_FILES
    print(f"Модель {repo_id} -> {dest_dir}", flush=True)
    print(f"Файлы: {', '.join(files)}", flush=True)
    for fn in files:
        url = f"https://huggingface.co/{repo_id}/resolve/main/{fn}"
        dest = dest_dir / fn
        if dest.exists() and fn != "model.bin":
            print(f"  {fn}: уже есть", flush=True)
            continue
        state = {"pct": -10}

        def cb(done: int, total: int, fn=fn, state=state) -> None:
            if on_progress:
                on_progress(fn, done, total)
            if total > 0:
                pct = int(done / total * 100)
                if pct - state["pct"] >= 5 or done == total:
                    state["pct"] = pct
                    print(f"  {fn}: {done/1e6:.0f}/{total/1e6:.0f} МБ ({pct}%)", flush=True)

        try:
            download_file(url, dest, on_progress=cb)
        except Exception as e:  # noqa: BLE001
            if fn in ("preprocessor_config.json", "README.md"):
                print(f"  {fn}: пропущено ({e})", flush=True)
                continue
            raise
    (dest_dir / ".download_complete").write_text("ok", encoding="utf-8")
    for leftover in dest_dir.glob("*.size"):
        leftover.unlink(missing_ok=True)
    print(f"Готово: {dest_dir}", flush=True)
    return dest_dir


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    if not argv:
        print(__doc__)
        return 2
    repo = argv[0]
    name = argv[1] if len(argv) > 1 else None
    paths.ensure_dirs()
    last: Exception | None = None
    for attempt in range(1, 6):
        try:
            download_model(repo, name)
            return 0
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"попытка {attempt} не удалась: {type(e).__name__}: {e}", flush=True)
            if attempt < 5:
                time.sleep(5 * attempt)
    print(f"ОШИБКА: {type(last).__name__}: {last}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
