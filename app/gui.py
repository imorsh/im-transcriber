"""Minimal Tkinter GUI for the local transcriber."""
from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
import traceback
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from . import cuda, models, paths, secure_key, ui
from .transcribe import FORMATS_ALL, Cancelled, Pipeline, collect_files, resolve_model

TITLE = "Локальный транскрибатор"
VERSION = "1.0.13"
AUDIO_FILTER = [
    ("Аудио и видео", "*.mp3 *.wav *.m4a *.aac *.ogg *.opus *.flac *.wma *.amr "
                      "*.mp4 *.mkv *.mov *.avi *.webm *.m4v *.wmv *.flv *.ts"),
    ("Все файлы", "*.*"),
]


class _DropTarget:
    """Приём файлов, перетащенных из Проводника (WM_DROPFILES).

    Tk не умеет drag&drop сам, поэтому окну включается приём файлов средствами
    Windows и подменяется оконная процедура: на WM_DROPFILES достаём список путей
    и передаём его в приложение.
    """

    WM_DROPFILES = 0x0233
    GWLP_WNDPROC = -4

    def __init__(self, root: tk.Misc, on_paths) -> None:
        import ctypes
        from ctypes import wintypes

        self.root = root
        self.on_paths = on_paths
        # Пути складываем сюда, а разбираем уже в обычном цикле Tk (_poll): вызывать
        # Tk (after, виджеты) прямо из оконной процедуры нельзя — это ломает GIL
        # и роняет процесс.
        self.pending: list[list[str]] = []
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        shell32 = ctypes.WinDLL("shell32", use_last_error=True)
        self.user32, self.shell32 = user32, shell32
        self.hwnd = root.winfo_id()

        shell32.DragAcceptFiles.argtypes = [wintypes.HWND, wintypes.BOOL]
        shell32.DragQueryFileW.argtypes = [wintypes.HANDLE, wintypes.UINT,
                                           wintypes.LPWSTR, wintypes.UINT]
        shell32.DragQueryFileW.restype = wintypes.UINT
        shell32.DragFinish.argtypes = [wintypes.HANDLE]
        user32.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
        user32.SetWindowLongPtrW.restype = ctypes.c_void_p
        user32.CallWindowProcW.argtypes = [ctypes.c_void_p, wintypes.HWND, wintypes.UINT,
                                           wintypes.WPARAM, wintypes.LPARAM]
        user32.CallWindowProcW.restype = ctypes.c_ssize_t

        self._proc_type = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT,
                                             wintypes.WPARAM, wintypes.LPARAM)
        self._proc = self._proc_type(self._wndproc)
        self._old = user32.SetWindowLongPtrW(
            self.hwnd, self.GWLP_WNDPROC, ctypes.cast(self._proc, ctypes.c_void_p))

        windows = {self.hwnd}
        try:
            parent = user32.GetParent(self.hwnd)
            if parent:
                windows.add(parent)
        except Exception:  # noqa: BLE001
            pass
        for hwnd in windows:
            shell32.DragAcceptFiles(hwnd, True)
            # если программа запущена с правами повыше проводника — разрешаем сообщение
            try:
                user32.ChangeWindowMessageFilterEx(hwnd, self.WM_DROPFILES, 1, None)
                user32.ChangeWindowMessageFilterEx(hwnd, 0x0049, 1, None)   # WM_COPYGLOBALDATA
            except Exception:  # noqa: BLE001
                pass

    def _wndproc(self, hwnd, msg, wparam, lparam):
        if msg == self.WM_DROPFILES:
            try:
                paths = self._query(wparam)
                if paths:
                    self.pending.append(paths)     # только Python, без Tk
            except Exception:  # noqa: BLE001
                pass
            finally:
                try:
                    self.shell32.DragFinish(wparam)
                except Exception:  # noqa: BLE001
                    pass
            return 0
        return self.user32.CallWindowProcW(self._old, hwnd, msg, wparam, lparam)

    def _query(self, hdrop) -> list[str]:
        import ctypes
        count = self.shell32.DragQueryFileW(hdrop, 0xFFFFFFFF, None, 0)
        out: list[str] = []
        for i in range(count):
            length = self.shell32.DragQueryFileW(hdrop, i, None, 0)
            buf = ctypes.create_unicode_buffer(length + 1)
            self.shell32.DragQueryFileW(hdrop, i, buf, length + 1)
            if buf.value:
                out.append(buf.value)
        return out


class App(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(f"{TITLE} · версия {VERSION}")
        # все стандартные шрифты Tk — на 20 % крупнее; вместе со шрифтами
        # растягиваются кнопки, списки, поля ввода и подписи
        self._enlarge_fonts()
        screen_w = self.winfo_screenwidth()
        screen_h = self.winfo_screenheight()
        # размеры Tk уже в «логических» пикселях — учитывают масштаб Windows (125/150/225 %);
        # окно уменьшено на 20 %, затем ещё на 10 % (1040x880 -> 832x704 -> 749x634)
        width = min(880, screen_w - 20)
        height = min(666, screen_h - 40)
        x = max(0, (screen_w - width) // 2)
        y = max(0, (screen_h - height) // 2)
        self.geometry(f"{width}x{height}+{x}+{y}")
        self.minsize(min(640, width), min(360, height))
        self.cfg = paths.load_config()
        self.files: list[Path] = []
        self._durations: dict[Path, float] = {}
        self._file_status: dict[Path, str] = {}
        self._wizard: tk.Toplevel | None = None
        self._wizard_step = tk.IntVar(value=1)
        self._wizard_choice = tk.StringVar(value="gigaam")
        self.queue: queue.Queue = queue.Queue()
        self.cancel_event = threading.Event()
        self.worker: threading.Thread | None = None
        self.pipeline: Pipeline | None = None
        self.start_time: float | None = None
        self._opening = False
        self._build()
        try:
            self._drop = _DropTarget(self, self._on_drop)
        except Exception as e:  # noqa: BLE001
            self._drop = None
            self._log(f"! перетаскивание файлов недоступно: {type(e).__name__}: {e}")
        self._sync_model()
        self.after(120, self._poll)
        self.after(1000, self._tick)
        self.after(400, self._startup_model_check)
        if self.cfg.get("check_model_updates", True):
            self.after(2500, self._start_update_check)

    # ---------------------------------------------------------------- мастер
    def _wizard_exists(self) -> bool:
        try:
            return self._wizard is not None and self._wizard.winfo_exists()
        except Exception:  # noqa: BLE001
            return False

    def _startup_model_check(self) -> None:
        """Первый запуск: если моделей распознавания нет — показать мастер настройки."""
        if self.cfg.get("wizard_done") or self._wizard_exists():
            return
        installed = [m for m in models.installed_ids() if models.CATALOG[m]["kind"] == "asr"]
        if installed:
            return
        self._open_wizard()

    def _open_wizard(self) -> None:
        if self._wizard_exists():
            self._wizard.lift()
            return
        win = tk.Toplevel(self)
        self._wizard = win
        win.title("Первый запуск")
        win.geometry("760x470")
        win.minsize(680, 400)
        win.transient(self)
        win.configure(bg=ui.BG)
        try:
            win.grab_set()
        except Exception:  # noqa: BLE001
            pass
        win.protocol("WM_DELETE_WINDOW", self._wizard_skip)
        self._wizard_step.set(1)
        self._wizard_choice.set("gigaam")
        self._wizard_downloading = False
        self._wizard_target: str | None = None
        self._wizard_body = ttk.Frame(win)
        self._wizard_body.pack(fill="both", expand=True, padx=18, pady=(16, 6))
        foot = tk.Frame(win, bg=ui.BG)
        foot.pack(fill="x", padx=18, pady=(0, 14))
        self._wizard_skip_btn = ui.RoundButton(foot, "Пропустить", self._wizard_skip)
        self._wizard_skip_btn.pack(side="left")
        self._wizard_next_btn = ui.RoundButton(foot, "Далее", self._wizard_advance, kind="accent")
        self._wizard_next_btn.pack(side="right")
        self._wizard_back_btn = ui.RoundButton(foot, "Назад", lambda: self._wizard_goto(1))
        self._wizard_back_btn.pack(side="right", padx=8)
        self._render_wizard()

    def _wizard_skip(self) -> None:
        if getattr(self, "_wizard_downloading", False):
            self._log("! мастер закрыт — скачивание модели продолжается в фоне")
        self._finish_wizard(skipped=True)

    def _wizard_goto(self, step: int) -> None:
        if getattr(self, "_wizard_downloading", False):
            return
        self._wizard_step.set(step)
        self._render_wizard()

    def _wizard_advance(self) -> None:
        if getattr(self, "_wizard_downloading", False):
            return
        if self._wizard_step.get() == 1:
            self._wizard_goto(2)
            return
        choice = self._wizard_choice.get()
        if choice == "cloud":
            self._commit_cloud_key()
            if not (secure_key.has() or os.environ.get("DEEPSEEK_API_KEY")):
                messagebox.showinfo(TITLE, "Вставьте ключ API DeepSeek и нажмите «Готово» ещё раз.",
                                    parent=self._wizard)
                return
            self._finish_wizard()
            return
        model_id = "v4-rnnt" if choice == "gigaam" else "whisper-large-v3-turbo"
        if models.is_installed(model_id):
            self._finish_wizard()
            return
        self._wizard_downloading = True
        self._wizard_target = model_id
        self._wizard_next_btn.set_enabled(False)
        self._wizard_progress_var.set("Начинаю скачивание…")
        self._download_models_async([model_id])

    def _finish_wizard(self, *, skipped: bool = False) -> None:
        choice = self._wizard_choice.get()
        try:
            self._refresh_model_lists()
        except Exception:  # noqa: BLE001
            pass
        if not skipped:
            try:
                self._select_model_kind(choice)
            except Exception:  # noqa: BLE001
                pass
        self.cfg["wizard_done"] = True
        try:
            self._save_settings(self._collect_cfg())
        except Exception:  # noqa: BLE001
            pass
        if self._wizard_exists():
            self._wizard.destroy()
        self._wizard = None
        self._wizard_downloading = False
        self._wizard_target = None

    def _render_wizard(self) -> None:
        for w in self._wizard_body.winfo_children():
            w.destroy()
        body = self._wizard_body
        step = self._wizard_step.get()
        if step == 1:
            self._wizard_back_btn.pack_forget()
            self._wizard_skip_btn.pack(side="left")
            self._wizard_next_btn.set_text("Далее")
            self._wizard_next_btn.set_enabled(True)
            ttk.Label(body, text="Как распознавать аудио?",
                      font=("Segoe UI", 15, "bold")).pack(anchor="w")
            ttk.Label(body, foreground=ui.MUTED,
                      text="Модели в комплект не входят и скачиваются один раз. "
                           "Выбор потом можно изменить в настройках.").pack(anchor="w", pady=(4, 14))
            options = [
                ("gigaam", "GigaAM v4 RNN-T — локально · русский + английский · ~238 МБ",
                 "Рекомендуется: точная пунктуация, быстро на CPU, аудио не покидает компьютер"),
                ("whisper", "Whisper large-v3-turbo — локально · любые языки · ~1.6 ГБ",
                 "Если записи не только на русском; на CPU медленнее, на NVIDIA GPU быстрее"),
                ("cloud", "DeepSeek — облако · ключ API",
                 "Аудио кусками уходит на сервер DeepSeek; нужен интернет и ключ API"),
            ]
            for value, title, hint in options:
                box = tk.Frame(body, bg=ui.CARD, highlightbackground=ui.BORDER,
                               highlightthickness=1)
                box.pack(fill="x", pady=6)
                ttk.Radiobutton(box, text=title, value=value, variable=self._wizard_choice,
                                style="Card.TRadiobutton").pack(anchor="w", padx=10, pady=(8, 0))
                ttk.Label(box, text=hint, foreground=ui.MUTED,
                          background=ui.CARD).pack(anchor="w", padx=32, pady=(2, 8))
            return
        self._wizard_skip_btn.pack_forget()
        self._wizard_back_btn.pack(side="right", padx=8)
        choice = self._wizard_choice.get()
        if choice == "cloud":
            self._wizard_next_btn.set_text("Готово")
            self._wizard_next_btn.set_enabled(True)
            ttk.Label(body, text="Облачное распознавание DeepSeek",
                      font=("Segoe UI", 15, "bold")).pack(anchor="w")
            ttk.Label(body, foreground=ui.MUTED,
                      text="Ключ API хранится зашифрованным (Windows DPAPI), "
                           "не попадает в config.json и git.").pack(anchor="w", pady=(4, 12))
            row = ttk.Frame(body)
            row.pack(fill="x", pady=6)
            ttk.Label(row, text="Ключ API:").pack(side="left")
            self._wizard_key_entry = ttk.Entry(row, textvariable=self.cloud_key_var,
                                               show="•", width=34)
            self._wizard_key_entry.pack(side="left", padx=6)
            ui.RoundButton(row, "Вставить",
                           lambda: self._paste_entry(self._wizard_key_entry),
                           height=30, padx=12).pack(side="left")
            self._attach_entry_menu(self._wizard_key_entry)
            self._wizard_key_entry.bind("<Return>", lambda _e: self._commit_cloud_key())
            ttk.Label(body, textvariable=self.cloud_key_state,
                      foreground=ui.MUTED).pack(anchor="w", pady=(6, 0))
            return
        model_id = "v4-rnnt" if choice == "gigaam" else "whisper-large-v3-turbo"
        spec = models.CATALOG[model_id]
        self._wizard_next_btn.set_text(
            "Готово" if models.is_installed(model_id) else "Скачать и продолжить")
        self._wizard_next_btn.set_enabled(True)
        ttk.Label(body, text="Модель распознавания",
                  font=("Segoe UI", 15, "bold")).pack(anchor="w")
        ttk.Label(body, text=f"{spec['label']}  ·  ~{spec.get('size_mb', 0)} МБ",
                  font=("Segoe UI", 11)).pack(anchor="w", pady=(8, 2))
        ttk.Label(body, foreground=ui.MUTED,
                  text="Скачивается один раз с Hugging Face. Потом интернет не нужен."
                  ).pack(anchor="w")
        self._wizard_progress_var = tk.StringVar(value="")
        ttk.Label(body, textvariable=self._wizard_progress_var,
                  foreground=ui.MUTED).pack(anchor="w", pady=(14, 2))
        self._wizard_bar = ttk.Progressbar(body, mode="determinate", maximum=100)
        self._wizard_bar.pack(fill="x", pady=(2, 0))

    def _start_update_check(self) -> None:
        """Фоновая проверка обновлений скачанных моделей (не мешает работе)."""
        def worker() -> None:
            try:
                updates = models.check_updates(
                    on_status=lambda m: self.queue.put(("log", m)))
            except Exception as e:  # noqa: BLE001
                self.queue.put(("log", f"проверка обновлений не удалась: {type(e).__name__}: {e}"))
                return
            if updates:
                names = ", ".join(u["label"] for u in updates)
                self.queue.put(("log", "есть обновления моделей: " + names
                                      + " — «Модели…» → «Проверить обновления»"))
        threading.Thread(target=worker, daemon=True).start()

    def _download_model_async(self, model_id: str) -> None:
        self._download_models_async([model_id])

    def _download_models_async(self, model_ids: list[str]) -> None:
        """Скачивает одну или несколько моделей подряд с общим прогрессом."""
        if getattr(self, "_downloading", None):
            messagebox.showinfo(TITLE, "Скачивание модели уже идёт.")
            return
        model_ids = [m for m in model_ids if not models.is_installed(m)]
        if not model_ids:
            messagebox.showinfo(TITLE, "Выбранные модели уже установлены.")
            return
        self._downloading = ",".join(model_ids)
        labels = [models.CATALOG[m]["label"] for m in model_ids]
        self._log("Скачиваю модели: " + ", ".join(labels))
        self.status_var.set("Скачивание модели: " + labels[0])
        total_size = sum(models.CATALOG[m].get("size_mb", 0) for m in model_ids) or 1.0
        done_mb = {"v": 0.0}

        def worker() -> None:
            try:
                for index, mid in enumerate(model_ids, 1):
                    spec = models.CATALOG[mid]
                    names = [f[0] for f in spec["files"]]
                    label = spec["label"]

                    def on_progress(name: str, done: int, total: int,
                                    mid: str = mid, label: str = label, index: int = index,
                                    spec: dict = spec, names: list[str] = names) -> None:
                        k = names.index(name) if name in names else 0
                        file_frac = (done / total) if total and total > 0 else 0.0
                        model_frac = (k + min(1.0, file_frac)) / max(1, len(names))
                        overall = (done_mb["v"] + spec.get("size_mb", 0) * model_frac) / total_size * 100
                        text = (f"({index}/{len(model_ids)}) {label} — {name}  "
                                f"{int(model_frac * 100)}%")
                        self.queue.put(("models_progress", min(100.0, overall), text))

                    models.download(mid,
                                    on_progress=on_progress,
                                    on_status=lambda m, mid=mid: self.queue.put(
                                        ("log", "   " + m)))
                    done_mb["v"] += spec.get("size_mb", 0)
                    self.queue.put(("log", f"✓ модель установлена: {label}"))
                    self.queue.put(("models_changed", None))
            except Exception as e:  # noqa: BLE001
                self.queue.put(("log", f"✗ ошибка скачивания: {type(e).__name__}: {e}"))
                self.queue.put(("models_progress", None, f"Ошибка: {e}"))
            finally:
                self._downloading = None
                self.queue.put(("models_done", None))

        threading.Thread(target=worker, daemon=True).start()

    def _refresh_model_lists(self) -> None:
        """Перечитывает установленные модели после скачивания."""
        current = self.model_var.get() if hasattr(self, "model_var") else None
        self._model_options_list = self._build_model_options()
        self._model_by_label = {o[0]: (o[1], o[2]) for o in self._model_options_list}
        self.model_cb.configure(values=[o[0] for o in self._model_options_list])
        if current in self._model_by_label:
            self.model_var.set(current)
        else:
            self._select_default_model()
        self._sync_model()
        try:
            self._sync_options_availability()
        except Exception:  # noqa: BLE001
            pass

    def _open_models_window(self) -> None:
        """Окно со списком моделей: что установлено, что можно скачать."""
        win = getattr(self, "_models_win", None)
        try:
            if win is not None and win.winfo_exists():
                win.lift()
                self._fill_models_list()
                return
        except Exception:  # noqa: BLE001
            pass
        win = tk.Toplevel(self)
        self._models_win = win
        win.title("Модели")
        win.geometry("720x420")
        win.transient(self)
        body = ttk.Frame(win)
        body.pack(fill="both", expand=True, padx=10, pady=8)
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)
        self._models_list = tk.Listbox(body, activestyle="dotbox", selectmode="extended")
        self._models_list.grid(row=0, column=0, sticky="nsew")
        sb = ttk.Scrollbar(body, orient="vertical", command=self._models_list.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self._models_list.configure(yscrollcommand=sb.set)
        prog = ttk.Frame(win)
        prog.pack(fill="x", padx=10, pady=(0, 4))
        self._models_progress_var = tk.StringVar(value="Ctrl/Shift — выбрать несколько моделей")
        ttk.Label(prog, textvariable=self._models_progress_var, foreground="#333").pack(anchor="w")
        self._models_bar = ttk.Progressbar(prog, mode="determinate", maximum=100)
        self._models_bar.pack(fill="x", pady=(2, 0))
        foot = ttk.Frame(win)
        foot.pack(fill="x", padx=10, pady=(0, 10))
        ttk.Button(foot, text="Скачать выбранные", command=self._download_selected).pack(side="left")
        ttk.Button(foot, text="Проверить обновления", command=self._check_updates_click).pack(side="left", padx=6)
        ttk.Button(foot, text="Закрыть", command=win.destroy).pack(side="right")
        self._fill_models_list()

    def _fill_models_list(self) -> None:
        lst = getattr(self, "_models_list", None)
        if lst is None:
            return
        lst.delete(0, "end")
        self._models_order = list(models.CATALOG)
        for mid in self._models_order:
            spec = models.CATALOG[mid]
            mark = "✓" if models.is_installed(mid) else " "
            kind = {"asr": "ASR", "llm": "LLM", "diar": "голоса"}.get(spec["kind"], "")
            lst.insert("end", f" [{mark}] {spec['label']}  ·  {kind}  ·  ~{spec.get('size_mb', 0)} МБ")

    def _download_selected(self) -> None:
        lst = getattr(self, "_models_list", None)
        if lst is None:
            return
        sel = lst.curselection()
        if not sel:
            messagebox.showinfo(TITLE, "Выберите одну или несколько моделей в списке.")
            return
        chosen = [self._models_order[i] for i in sel]
        todo = [m for m in chosen if not models.is_installed(m)]
        already = [models.CATALOG[m]["label"] for m in chosen if models.is_installed(m)]
        if already:
            self._log("уже установлены (пропускаю): " + ", ".join(already))
        if not todo:
            messagebox.showinfo(TITLE, "Выбранные модели уже установлены.")
            return
        self._download_models_async(todo)

    def _check_updates_click(self) -> None:
        self._log("Проверяю обновления моделей…")

        def worker() -> None:
            try:
                updates = models.check_updates(on_status=lambda m: self.queue.put(("log", m)))
                if not updates:
                    self.queue.put(("log", "обновлений моделей нет (скачанные актуальны)"))
            except Exception as e:  # noqa: BLE001
                self.queue.put(("log", f"✗ проверка не удалась: {type(e).__name__}: {e}"))

        threading.Thread(target=worker, daemon=True).start()

    def _enlarge_fonts(self) -> None:
        """Делает стандартные шрифты Tk на 32 % крупнее исходных (1.2 × 1.1)."""
        import tkinter.font as tkfont
        for name in ("TkDefaultFont", "TkTextFont", "TkHeadingFont", "TkMenuFont",
                     "TkFixedFont", "TkCaptionFont", "TkSmallCaptionFont",
                     "TkIconFont", "TkTooltipFont"):
            try:
                font = tkfont.nametofont(name, root=self)
                size = int(font.cget("size"))
                if size:
                    font.configure(size=int(round(size * 1.32)))
            except Exception:  # noqa: BLE001
                continue

    # ------------------------------------------------------------- engine ui
    VARIANT_HINTS = {
        "v4-rnnt": "рус + англ · самая точная",
        "v4-ctc": "рус + англ · быстрее RNN-T",
        "v3-rnnt": "только рус · точнее v3 CTC",
        "v3-ctc": "только рус · самый быстрый",
    }

    MODEL_LABELS = {
        "v4-rnnt": "GigaAM v4 RNN-T",
        "v4-ctc": "GigaAM v4 CTC",
        "v3-rnnt": "GigaAM v3 RNN-T",
        "v3-ctc": "GigaAM v3 CTC",
        "nemo-ru-ctc": "NVIDIA FastConformer-ru",
    }

    def _build_model_options(self) -> list[tuple[str, str, str]]:
        """Список (подпись, движок, идентификатор): движок+модель+локально/облако."""
        options: list[tuple[str, str, str]] = []
        all_models = paths.available_gigaam_models()
        for v in paths.GIGAAM_ORDER:
            if v in all_models:
                title = self.MODEL_LABELS.get(v, paths.gigaam_variant_label(v))
                lang = "ru+en" if v.startswith("v4") else "ru"
                options.append((f"{title} · {lang} · локально", "gigaam", v))
        if "nemo-ru-ctc" in all_models:
            options.append(("NVIDIA FastConformer-ru · ru · локально", "nemo", "nemo-ru-ctc"))
        for w in sorted(paths.available_whisper_models().keys()):
            name = "Whisper large-v3-turbo" if "turbo" in w else f"Whisper {w}"
            options.append((f"{name} · любые языки · локально", "whisper", w))
        options.append(("DeepSeek · облако (API)", "cloud", ""))
        return options

    def _select_default_model(self) -> None:
        self._model_by_label = {o[0]: (o[1], o[2]) for o in self._model_options_list}
        cfg = self.cfg
        wanted = (cfg.get("engine") or "whisper").lower()
        target = None
        for label, (kind, ident) in self._model_by_label.items():
            if wanted == "cloud" and kind == "cloud":
                target = label
                break
            if wanted == "nemo" and kind == "nemo":
                target = label
                break
            if wanted == "gigaam" and kind == "gigaam":
                if ident == paths.resolve_gigaam_variant(cfg.get("gigaam_model")):
                    target = label
                    break
            if wanted == "whisper" and kind == "whisper" and ident == cfg.get("model"):
                target = label
                break
        for wanted_kind in ("gigaam", "whisper", "cloud"):
            if target is not None:
                break
            for label, (kind, _ident) in self._model_by_label.items():
                if kind == wanted_kind:
                    target = label
                    break
        self.model_var.set(target or next(iter(self._model_by_label), ""))

    def _selected_model(self) -> tuple[str, str]:
        return self._model_by_label.get(self.model_var.get(), ("cloud", ""))

    def _select_model_kind(self, kind: str) -> None:
        for label, (k, _ident) in getattr(self, "_model_by_label", {}).items():
            if k == kind:
                self.model_var.set(label)
                break
        self._sync_model()

    def _model_hint(self, kind: str, ident: str) -> str:
        if kind == "cloud":
            text = ("DeepSeek — распознавание в облаке: аудио кусками уходит на сервер "
                    "DeepSeek, нужен интернет и ключ API (поле внизу настроек).")
            if not self._has_cloud_key():
                text += " Ключ API пока не задан — без него облако не заработает."
            return text
        if kind == "gigaam":
            title = self.MODEL_LABELS.get(ident, paths.gigaam_variant_label(ident))
            hint = self.VARIANT_HINTS.get(ident, "")
            return f"{title} — {hint}. Локально, CPU, пунктуация сразу."
        if kind == "nemo":
            return ("NVIDIA FastConformer-ru — только русский, самый быстрый черновой вариант "
                    "(без пунктуации). Локально, CPU.")
        name = "large-v3-turbo" if ident == "large-v3-turbo" else ident
        if getattr(self, "_gpu", False):
            where = "Видеокарта NVIDIA найдена — будет использована."
        else:
            where = ("Видеокарта NVIDIA не найдена — работает на CPU (медленнее). Для GPU нужны "
                     "драйвер NVIDIA и CUDA-библиотеки (requirements-gpu.txt).")
        return f"Whisper {name} — любые языки, локально. {where}"

    def _has_local_models(self) -> bool:
        try:
            return bool(paths.available_gigaam_models()) or bool(paths.available_whisper_models())
        except Exception:  # noqa: BLE001
            return False

    def _has_cloud_key(self) -> bool:
        try:
            return secure_key.has() or bool(os.environ.get("DEEPSEEK_API_KEY"))
        except Exception:  # noqa: BLE001
            return False

    def _sync_model(self) -> None:
        kind, ident = self._selected_model()
        if not self._has_local_models() and not self._has_cloud_key():
            self.mode_badge.configure(text="не настроен механизм распознавания",
                                      foreground="#c62828")
        elif kind == "cloud":
            self.mode_badge.configure(text="ОБЛАКО · DeepSeek", foreground="#c62828")
        else:
            self.mode_badge.configure(text="локально", foreground="#1b7f3b")
        try:
            self.model_hint.configure(text=self._model_hint(kind, ident))
        except Exception:  # noqa: BLE001
            pass

    def _sync_variant_hint(self) -> None:
        self._sync_model()

    # ------------------------------------------------------------------- UI
    def _build(self) -> None:
        ui.apply_styles(self)
        self.configure(bg=ui.BG)
        self._small_font = tkfont.nametofont("TkDefaultFont").copy()
        try:
            self._small_font.configure(size=max(8, int(self._small_font.cget("size")) - 2))
        except Exception:  # noqa: BLE001
            pass

        header = ttk.Frame(self)
        header.pack(fill="x", padx=12, pady=(5, 0))
        header_line1 = ttk.Frame(header)
        header_line1.pack(fill="x")
        ttk.Label(header_line1, text="🎙  Транскрибатор аудио",
                  font=("Segoe UI", 18, "bold")).pack(side="left")
        self.mode_badge = ttk.Label(header_line1, text="локально",
                                    font=("Segoe UI", 13, "bold"),
                                    foreground=ui.LOCAL_COLOR)
        self.mode_badge.pack(side="right")
        self.mode_hint = None

        bottom = ttk.Frame(self)
        bottom.pack(side="bottom", fill="x", padx=12, pady=(0, 6))
        self.bottom = bottom

        tabs = ttk.Notebook(self)
        tabs.pack(fill="both", expand=True, padx=12, pady=(0, 2))
        self.tabs = tabs

        # --- вкладка «Файлы»: белая карточка, список со статусами, зона перетаскивания
        files_tab = ttk.Frame(tabs)
        tabs.add(files_tab, text="  Файлы  ")
        files_card = ui.Card(files_tab, padding=10)
        files_card.pack(fill="both", expand=True, padx=2, pady=(6, 4))
        fb = files_card.body
        row = tk.Frame(fb, bg=ui.CARD)
        row.pack(fill="x")
        self.add_files_btn = ui.RoundButton(row, "Добавить файлы…", self._add_files)
        self.add_files_btn.pack(side="left")
        self.add_folder_btn = ui.RoundButton(row, "Добавить папку…", self._add_folder)
        self.add_folder_btn.pack(side="left", padx=8)
        self.clear_btn = ui.RoundButton(row, "Очистить", self._clear_files)
        self.clear_btn.pack(side="left")
        self.count_label = tk.Label(row, text="ничего не выбрано", bg=ui.CARD, fg=ui.MUTED)
        self.count_label.pack(side="right")
        self.file_rows = ui.FileRows(fb, on_open=self._open_result, on_remove=self._remove_file)
        self.file_rows.pack(fill="both", expand=True, pady=(8, 6))
        self.file_list = self.file_rows      # совместимость с прежним кодом
        self.drop_hint = ui.DropHint(
            fb, "Перетащите файлы или папку сюда — можно прямо на это окно")
        self.drop_hint.pack(fill="x")

        # --- вкладка «Настройки» (внутри своя прокрутка)
        cfg_tab = ttk.Frame(tabs)
        tabs.add(cfg_tab, text="  Настройки  ")
        cfg_tab.rowconfigure(0, weight=1)
        cfg_tab.columnconfigure(0, weight=1)
        canvas = tk.Canvas(cfg_tab, highlightthickness=0, borderwidth=0, bg=ui.BG)
        vbar = ttk.Scrollbar(cfg_tab, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vbar.set)
        canvas.grid(row=0, column=0, sticky="nsew")
        vbar.grid(row=0, column=1, sticky="ns")
        inner = ttk.Frame(canvas)
        window_id = canvas.create_window((0, 0), window=inner, anchor="nw")
        self.canvas = canvas
        self.vbar = vbar

        def _fit_scroll(_event=None) -> None:
            canvas.configure(scrollregion=canvas.bbox("all"))
            try:
                need = inner.winfo_reqheight() > canvas.winfo_height() + 2
                if need and not vbar.winfo_ismapped():
                    vbar.grid()
                elif not need and vbar.winfo_ismapped():
                    vbar.grid_remove()
            except Exception:  # noqa: BLE001
                pass

        inner.bind("<Configure>", _fit_scroll)
        canvas.bind("<Configure>", lambda e: (canvas.itemconfigure(window_id, width=e.width),
                                              _fit_scroll()))

        def _wheel(event) -> None:
            canvas.yview_scroll(int(-event.delta / 120), "units")

        # колесо крутит настройки только когда курсор над ними — журнал скроллится сам
        canvas.bind("<Enter>", lambda e: canvas.bind_all("<MouseWheel>", _wheel))
        canvas.bind("<Leave>", lambda e: canvas.unbind_all("<MouseWheel>"))

        # --- options
        opts = ttk.Frame(inner)
        opts.pack(fill="both", expand=True, padx=2, pady=2)

        def section(title: str) -> None:
            ttk.Label(opts, text=title, font=("Segoe UI", 10, "bold")).pack(
                anchor="w", padx=8, pady=(3, 0))
            tk.Frame(opts, bg=ui.BORDER, height=1).pack(fill="x", padx=8, pady=(1, 2))

        # варианты моделей: один выпадающий список, движок определяется выбором
        self._gpu = cuda.cuda_available()
        self._model_options_list = self._build_model_options()

        section("Модель")

        model_row = ttk.Frame(opts)
        model_row.pack(fill="x", padx=8, pady=(0, 2))
        ttk.Label(model_row, text="Модель:").pack(side="left")
        self.model_var = tk.StringVar()
        self.model_cb = ttk.Combobox(model_row, textvariable=self.model_var, state="readonly",
                                     width=54,
                                     values=[o[0] for o in self._model_options_list])
        self.model_cb.pack(side="left", padx=6)
        self.model_cb.bind("<<ComboboxSelected>>", lambda _e: self._sync_model())
        self._select_default_model()

        self.model_hint = ttk.Label(opts, text="", foreground=ui.MUTED, wraplength=800,
                                    justify="left")
        self.model_hint.pack(anchor="w", padx=8, pady=(0, 2))

        model_btn_row = ttk.Frame(opts)
        model_btn_row.pack(fill="x", padx=8, pady=(0, 2))
        self.models_btn = ui.RoundButton(model_btn_row, "Модели…", self._open_models_window)
        self.models_btn.pack(side="left")
        self.upd_var = tk.BooleanVar(value=bool(self.cfg.get("check_model_updates", True)))
        ttk.Checkbutton(model_btn_row, text="проверять обновления моделей при запуске",
                        variable=self.upd_var).pack(side="left", padx=10)

        section("Результаты")

        grid = ttk.Frame(opts)
        grid.pack(fill="x", padx=8, pady=(0, 2))
        grid.columnconfigure(1, weight=1)
        ttk.Label(grid, text="Папка результатов:").grid(row=0, column=0, sticky="w")
        self.out_var = tk.StringVar(value=str(paths.resolve_output_dir(self.cfg.get("output_dir"))))
        self.out_entry = ttk.Entry(grid, textvariable=self.out_var)
        self.out_entry.grid(row=0, column=1, sticky="ew", padx=(6, 6))
        self._attach_entry_menu(self.out_entry)
        self.pick_out_btn = ui.RoundButton(grid, "…", self._pick_out, padx=12, height=30)
        self.pick_out_btn.grid(row=0, column=2, sticky="w")

        fmt_row = ttk.Frame(opts)
        fmt_row.pack(fill="x", padx=8, pady=(2, 2))
        ttk.Label(fmt_row, text="Форматы:").pack(side="left")
        self.fmt_vars: dict[str, tk.BooleanVar] = {}
        for fmt in FORMATS_ALL:
            var = tk.BooleanVar(value=fmt in self.cfg.get("formats", ["txt", "srt", "docx"]))
            self.fmt_vars[fmt] = var
            ttk.Checkbutton(fmt_row, text=fmt.upper(), variable=var).pack(side="left", padx=4)

        diar_row = ttk.Frame(opts)
        diar_row.pack(fill="x", padx=8, pady=(0, 2))
        self.diar_var = tk.BooleanVar(value=bool(self.cfg.get("diarize", True)))
        self.diar_cb = ttk.Checkbutton(diar_row,
                                       text="Разделять по спикерам (число голосов — авто)",
                                       variable=self.diar_var)
        self.diar_cb.pack(side="left")
        self.diar_note = ttk.Label(diar_row, text="", foreground=ui.WARN, wraplength=360)
        self.diar_note.pack(side="left", padx=8)
        self.speakers_var = None
        self.maxspk_var = None
        self.names_var = None

        ts_row = ttk.Frame(opts)
        ts_row.pack(fill="x", padx=8, pady=(0, 2))
        self.ts_var = tk.BooleanVar(value=bool(self.cfg.get("timestamps", True)))
        ttk.Checkbutton(ts_row, text="Таймкоды в тексте (TXT и DOCX)",
                        variable=self.ts_var).pack(side="left")

        summary_row = ttk.Frame(opts)
        summary_row.pack(fill="x", padx=8, pady=(0, 4))
        self.summary_var = tk.BooleanVar(value=bool(self.cfg.get("summary", False)))
        self.summary_cb = ttk.Checkbutton(summary_row,
                                          text="Сделать резюме встречи (локальная LLM)",
                                          variable=self.summary_var)
        self.summary_cb.pack(side="left")
        self.summary_hint = ttk.Label(
            summary_row, text="  локально; несколько минут для длинной встречи",
            foreground=ui.MUTED, wraplength=380)
        self.summary_hint.pack(side="left")

        # ключ DeepSeek — отдельно, в самом низу настроек (вне блока результатов)
        tk.Frame(opts, bg=ui.BORDER, height=1).pack(fill="x", padx=8, pady=(6, 4))
        cloud_key_row = ttk.Frame(opts)
        cloud_key_row.pack(fill="x", padx=8, pady=(0, 6))
        ttk.Label(cloud_key_row, text="Ключ DeepSeek:").pack(side="left")
        # ключ хранится зашифрованным (DPAPI); в поле — звёздочки, чтобы было видно,
        # что ключ задан. Сам ключ в config.json не пишется.
        saved_key = secure_key.load()
        self.cloud_key_var = tk.StringVar(value=saved_key)
        self.cloud_key_entry = ttk.Entry(cloud_key_row, textvariable=self.cloud_key_var,
                                         show="•", width=30)
        self.cloud_key_entry.pack(side="left", padx=6)
        self.paste_key_btn = ui.RoundButton(
            cloud_key_row, "Вставить", lambda: self._paste_entry(self.cloud_key_entry),
            height=30, padx=12)
        self.paste_key_btn.pack(side="left")
        self.cloud_key_state = tk.StringVar(
            value="ключ сохранён" if saved_key else "ключ не задан")
        ttk.Label(cloud_key_row, textvariable=self.cloud_key_state,
                  foreground=ui.MUTED).pack(side="left", padx=6)
        self.cloud_url_var = tk.StringVar(
            value=self.cfg.get("cloud_base_url", "https://api.deepseek.com"))
        self._attach_entry_menu(self.cloud_key_entry)
        self.cloud_key_entry.bind("<FocusOut>", lambda _e: self._commit_cloud_key())
        self.cloud_key_entry.bind("<Return>", lambda _e: self._commit_cloud_key())

        # --- progress / actions: белая карточка внизу
        bottom_card = ui.Card(bottom, padding=10)
        bottom_card.pack(fill="x")
        footer = tk.Frame(bottom, bg=ui.BG)
        footer.pack(fill="x", pady=(2, 0))
        self.author_label = tk.Label(footer, text="github.com/imorsh", bg=ui.BG,
                                     fg=ui.MUTED, font=self._small_font, cursor="hand2")
        self.author_label.pack(side="right")
        self.author_label.bind("<Button-1>", lambda _e: self._open_author())
        prog = bottom_card.body
        head = tk.Frame(prog, bg=ui.CARD)
        head.pack(fill="x")
        self.phase_var = tk.StringVar(value="Готов к работе")
        self.phase_label = ttk.Label(head, textvariable=self.phase_var,
                                     font=("Segoe UI", 12, "bold"), background=ui.CARD)
        self.phase_label.pack(side="left")
        self.elapsed_var = tk.StringVar(value="")
        ttk.Label(head, textvariable=self.elapsed_var, foreground=ui.MUTED,
                  background=ui.CARD).pack(side="right")
        self.rate_var = tk.StringVar(value="")
        ttk.Label(head, textvariable=self.rate_var, foreground=ui.ACCENT,
                  background=ui.CARD).pack(side="right", padx=(0, 12))

        # сегменты этапов
        self.stage_frame = tk.Frame(prog, bg=ui.CARD)
        self.stage_frame.pack(fill="x", pady=(4, 0))
        self._stage_count = 0
        self._stage_labels: list[tk.Label] = []

        self.progress = ttk.Progressbar(prog, mode="determinate", maximum=100)
        self.progress.pack(fill="x", pady=(4, 0))
        self.activity = ttk.Progressbar(prog, mode="indeterminate")
        self.status_var = tk.StringVar(value="")
        self.status_label = ttk.Label(prog, textvariable=self.status_var, foreground="#444",
                                      background=ui.CARD, wraplength=700, justify="left")
        self.status_label.pack(anchor="w", pady=(2, 0))

        act = tk.Frame(prog, bg=ui.CARD)
        act.pack(fill="x", pady=(8, 0))
        self.start_btn = ui.RoundButton(act, "Начать", self._start, kind="accent", height=36)
        self.start_btn.pack(side="left")
        self.stop_btn = ui.RoundButton(act, "Остановить", self._stop, height=36)
        self.stop_btn.pack(side="left", padx=8)
        self.stop_btn.set_enabled(False)
        self.open_out_btn = ui.RoundButton(act, "Открыть папку результатов",
                                           self._open_out, height=36)
        self.open_out_btn.pack(side="right")

        # --- вкладка «Журнал»
        log_tab = ttk.Frame(tabs)
        tabs.add(log_tab, text="  Журнал  ")
        log_tab.rowconfigure(1, weight=1)
        log_tab.columnconfigure(0, weight=1)
        log_bar = tk.Frame(log_tab, bg=ui.BG)
        log_bar.grid(row=0, column=0, columnspan=2, sticky="ew", padx=2, pady=(4, 2))
        self.save_log_btn = ui.RoundButton(log_bar, "Сохранить журнал…", self._save_log)
        self.save_log_btn.pack(side="left")
        self.log = tk.Text(log_tab, height=6, state="disabled", wrap="word",
                           relief="flat", bd=0, bg=ui.CARD, fg=ui.TEXT,
                           padx=10, pady=8, highlightthickness=1,
                           highlightbackground=ui.BORDER, highlightcolor=ui.BORDER)
        self.log.grid(row=1, column=0, sticky="nsew", padx=(2, 0), pady=(0, 0))
        lsb = ttk.Scrollbar(log_tab, orient="vertical", command=self.log.yview)
        lsb.grid(row=1, column=1, sticky="ns", pady=(0, 2))
        self.log.configure(yscrollcommand=lsb.set)
        self.log.tag_configure("error", foreground=ui.DANGER)
        self.log.tag_configure("ok", foreground=ui.LOCAL_COLOR)
        self.log.tag_configure("stage", foreground=ui.ACCENT, font=("Segoe UI", 10, "bold"))
        self.log.tag_configure("head", foreground=ui.ACCENT, font=("Segoe UI", 10, "bold"))
        self._sync_options_availability()

    # ---------------------------------------------------- доступность опций
    def _diar_ready(self) -> bool:
        try:
            seg, emb = paths.available_diar_models()
            if not (seg and emb):
                return False
            import sherpa_onnx  # noqa: F401
            return True
        except Exception:  # noqa: BLE001
            return False

    def _summary_ready(self) -> bool:
        try:
            from .summarize import Summarizer
            return Summarizer(on_status=lambda _m: None).available()
        except Exception:  # noqa: BLE001
            return False

    def _sync_options_availability(self) -> None:
        """Спикеры и резюме — только при наличии нужных моделей; иначе выключены и с пояснением."""
        try:
            if self._diar_ready():
                self.diar_cb.configure(state="normal")
                self.diar_note.configure(text="")
            else:
                self.diar_var.set(False)
                self.diar_cb.configure(state="disabled")
                self.diar_note.configure(
                    text="недоступно: нет моделей спикеров — «Модели…»")
            if self._summary_ready():
                self.summary_cb.configure(state="normal")
                self.summary_hint.configure(
                    text="  локально; несколько минут для длинной встречи",
                    foreground=ui.MUTED)
            else:
                self.summary_var.set(False)
                self.summary_cb.configure(state="disabled")
                self.summary_hint.configure(
                    text="недоступно: нет модели резюме или llama-server — «Модели…»",
                    foreground=ui.WARN)
        except Exception:  # noqa: BLE001
            pass

    # -------------------------------------------------------------- helpers
    def _log(self, msg: str) -> None:
        text = str(msg)
        stripped = text.strip()
        tag: tuple[str, ...] = ()
        if stripped.startswith(("✗", "!")):
            tag = ("error",)
        elif stripped.startswith("✓"):
            tag = ("ok",)
        elif stripped.startswith("▶"):
            tag = ("stage",)
        elif stripped.startswith("Итого") or (stripped.startswith("[") and "/" in stripped[:8]):
            tag = ("head",)
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n", tag)
        self.log.see("end")
        self.log.configure(state="disabled")

    def _save_log(self) -> None:
        try:
            content = self.log.get("1.0", "end").rstrip() + "\n"
        except Exception:  # noqa: BLE001
            content = ""
        path = filedialog.asksaveasfilename(title="Сохранить журнал", defaultextension=".txt",
                                            initialfile="transcriber-log.txt",
                                            filetypes=[("Текст", "*.txt"), ("Все файлы", "*.*")])
        if not path:
            return
        try:
            Path(path).write_text(content, encoding="utf-8")
            self._log(f"журнал сохранён: {path}")
        except Exception as e:  # noqa: BLE001
            self._log(f"✗ не удалось сохранить журнал: {type(e).__name__}: {e}")

    def _blink_stop(self) -> None:
        job = getattr(self, "_blink_job", None)
        if job:
            try:
                self.after_cancel(job)
            except Exception:  # noqa: BLE001
                pass
        self._blink_job = None

    def _show_done(self, ok: int, failed: int) -> None:
        """«Готово» крупнее и ярче, мигает пару раз; при ошибках — красным."""
        color = ui.DANGER if failed else ui.LOCAL_COLOR
        self.phase_label.configure(font=("Segoe UI", 15, "bold"), foreground=color)
        self._blink_stop()
        state = {"n": 0}

        def tick() -> None:
            state["n"] += 1
            if state["n"] > 5:
                self._blink_job = None
                try:
                    self.phase_label.configure(foreground=color)
                except Exception:  # noqa: BLE001
                    pass
                return
            try:
                self.phase_label.configure(foreground=ui.CARD if state["n"] % 2 else color)
            except Exception:  # noqa: BLE001
                return
            self._blink_job = self.after(180, tick)

        tick()

    def _stage_all_done(self) -> None:
        for lbl in getattr(self, "_stage_labels", []):
            try:
                lbl.configure(bg="#e6f4ea", fg=ui.LOCAL_COLOR)
            except Exception:  # noqa: BLE001
                pass

    def _stage_reset(self) -> None:
        for w in self.stage_frame.winfo_children():
            w.destroy()
        self._stage_count = 0
        self._stage_labels = []

    def _stage_update(self, number: int, count: int, title: str) -> None:
        """Сегменты этапов: пройденные — зелёные, текущий — синий, будущие — серые."""
        if count != self._stage_count:
            self._stage_reset()
            self._stage_count = count
            for i in range(1, count + 1):
                lbl = tk.Label(self.stage_frame, text=str(i), bg="#f0f0f0", fg=ui.MUTED,
                               font=self._small_font, padx=8, pady=2)
                lbl.pack(side="left", padx=(0, 6))
                self._stage_labels.append(lbl)
        for i, lbl in enumerate(self._stage_labels, 1):
            if i < number:
                bg, fg = "#e6f4ea", ui.LOCAL_COLOR
            elif i == number:
                bg, fg = ui.ACCENT, "#ffffff"
            else:
                bg, fg = "#f0f0f0", ui.MUTED
            lbl.configure(bg=bg, fg=fg)
        if 1 <= number <= len(self._stage_labels):
            self._stage_labels[number - 1].configure(text=f"{number}. {title}")

    def _media_duration(self, p: Path) -> float:
        if p in self._durations:
            return self._durations[p]
        duration = 0.0
        try:
            if p.suffix.lower() == ".wav":
                import wave
                with wave.open(str(p)) as w:
                    duration = w.getnframes() / max(1, w.getframerate())
            else:
                import av
                with av.open(str(p)) as container:
                    if container.duration:
                        duration = container.duration / 1_000_000
        except Exception:  # noqa: BLE001
            duration = 0.0
        self._durations[p] = duration
        return duration

    def _refresh_files(self) -> None:
        if not hasattr(self, "file_rows"):
            return
        items = []
        for f in self.files:
            status = self._file_status.get(f, "queued")
            items.append((f, self._media_duration(f), status))
        self.file_rows.set_files(items)
        self.count_label.configure(
            text=f"выбрано: {len(self.files)}" if self.files else "ничего не выбрано")

    def _remove_file(self, index: int) -> None:
        if not (0 <= index < len(self.files)):
            return
        if self.worker and self.worker.is_alive():
            self._log("! идёт обработка — список пока менять нельзя")
            return
        removed = self.files.pop(index)
        self._file_status.pop(removed, None)
        self._refresh_files()

    def _open_result(self, index: int) -> None:
        """Открыть результат обработки файла (или папку результатов)."""
        if not (0 <= index < len(self.files)):
            return
        src = self.files[index]
        out_dir = paths.resolve_output_dir(self.out_var.get())
        for suffix in (".txt", ".docx", ".srt", ".vtt", ".json"):
            candidate = out_dir / (src.stem + suffix)
            if candidate.exists():
                try:
                    os.startfile(str(candidate))
                except Exception:  # noqa: BLE001
                    pass
                return
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            os.startfile(str(out_dir))
        except Exception:  # noqa: BLE001
            pass

    def _add_files(self) -> None:
        try:
            chosen = filedialog.askopenfilenames(title="Выберите аудио или видео",
                                                 filetypes=AUDIO_FILTER,
                                                 initialdir=self._last_dir())
        except Exception as e:  # noqa: BLE001
            self._log(f"✗ не удалось открыть диалог выбора файлов: {type(e).__name__}: {e}")
            messagebox.showerror(TITLE, f"Не удалось открыть диалог выбора файлов:\n{e}")
            return
        if chosen:
            self.cfg["last_dir"] = str(Path(chosen[0]).parent)
            self._save_settings()
        for c in chosen:
            p = Path(c)
            if p not in self.files:
                self.files.append(p)
        self._refresh_files()

    def _add_folder(self) -> None:
        try:
            d = filedialog.askdirectory(title="Выберите папку с записями",
                                        initialdir=self._last_dir())
        except Exception as e:  # noqa: BLE001
            self._log(f"✗ не удалось открыть диалог выбора папки: {type(e).__name__}: {e}")
            messagebox.showerror(TITLE, f"Не удалось открыть диалог выбора папки:\n{e}")
            return
        if d:
            self.cfg["last_dir"] = str(Path(d))
            self._save_settings()
            found = collect_files([d], recursive=True)
            for p in found:
                if p not in self.files:
                    self.files.append(p)
            self._refresh_files()
            if not found:
                messagebox.showinfo(TITLE, "В папке не найдено аудио или видео файлов.")

    def _clear_files(self) -> None:
        self.files.clear()
        self._file_status.clear()
        self._refresh_files()

    def _on_drop(self, dropped: list[str]) -> None:
        """Файлы/папки, перетащенные в окно (из Проводника)."""
        found: list[Path] = []
        for raw in dropped:
            try:
                p = Path(raw)
                if p.is_dir():
                    found.extend(collect_files([str(p)], recursive=True))
                elif p.is_file() and p.suffix.lower() in paths.AUDIO_EXTS:
                    found.append(p)
            except Exception:  # noqa: BLE001
                continue
        added = 0
        for p in found:
            if p not in self.files:
                self.files.append(p)
                added += 1
        self._refresh_files()
        if dropped:
            try:
                first = Path(dropped[0])
                self.cfg["last_dir"] = str(first if first.is_dir() else first.parent)
                self._save_settings()
            except Exception:  # noqa: BLE001
                pass
        try:
            self.tabs.select(0)
        except Exception:  # noqa: BLE001
            pass
        if found:
            self._log(f"перетащено: добавлено {added} (всего файлов: {len(self.files)})")
            if added == 0:
                self._log("   все эти файлы уже в списке")
        else:
            self._log("! среди перетащенных нет аудио/видео")
            messagebox.showinfo(TITLE, "Перетащите аудио/видео файл или папку с записями.")

    def _pick_out(self) -> None:
        d = filedialog.askdirectory(title="Папка для результатов")
        if d:
            self.out_var.set(d)

    def _last_dir(self) -> str:
        saved = str(self.cfg.get("last_dir") or "").strip()
        if saved:
            try:
                if Path(saved).is_dir():
                    return saved
            except Exception:  # noqa: BLE001
                pass          # чужая/недоступная папка (PermissionError) — берём запасную
        for candidate in (paths.DEFAULT_IN, paths.ROOT):
            try:
                if candidate.is_dir():
                    return str(candidate)
            except Exception:  # noqa: BLE001
                continue
        return ""

    def _paste_entry(self, entry) -> None:
        """Вставляет текст из буфера обмена в поле (кнопка «Вставить»/меню)."""
        try:
            data = self.clipboard_get()
        except Exception:  # noqa: BLE001
            return
        if not data:
            return
        try:
            is_key = entry in (getattr(self, "cloud_key_entry", None),
                               getattr(self, "_wizard_key_entry", None))
            entry.focus_set()
            if is_key:
                # ключ вставляется целиком, а не дописывается к уже сохранённому
                entry.delete(0, "end")
            elif entry.selection_present():
                entry.delete("sel.first", "sel.last")
            entry.insert("insert", data)
        except Exception:  # noqa: BLE001
            pass
        try:
            if entry in (getattr(self, "cloud_key_entry", None),
                         getattr(self, "_wizard_key_entry", None)):
                self._commit_cloud_key()
        except Exception:  # noqa: BLE001
            pass

    def _commit_cloud_key(self) -> None:
        """Шифрует ключ (DPAPI) и оставляет в поле звёздочки как признак сохранения."""
        key = self.cloud_key_var.get().strip()
        if not key:
            # поле очистили — если ключ уже сохранён, показываем его снова звёздочками
            try:
                saved = secure_key.load()
            except Exception:  # noqa: BLE001
                saved = ""
            if saved:
                self.cloud_key_var.set(saved)
            self.cloud_key_state.set("ключ сохранён" if saved else "ключ не задан")
            return
        try:
            previous = secure_key.load()
        except Exception:  # noqa: BLE001
            previous = ""
        try:
            if key != previous:
                secure_key.save(key)
                self._log("ключ API DeepSeek сохранён (зашифрован локально)")
            self.cloud_key_state.set("ключ сохранён")
        except Exception as e:  # noqa: BLE001
            self._log(f"✗ не удалось сохранить ключ: {type(e).__name__}: {e}")
        try:
            self._sync_model()
        except Exception:  # noqa: BLE001
            pass

    def _attach_entry_menu(self, entry) -> None:
        """Правая кнопка мыши в поле: Вставить / Копировать / Вырезать / Очистить."""
        menu = tk.Menu(self, tearoff=False)
        menu.add_command(label="Вставить", command=lambda e=entry: self._paste_entry(e))
        menu.add_command(label="Копировать", command=lambda e=entry: e.event_generate("<<Copy>>"))
        menu.add_command(label="Вырезать", command=lambda e=entry: e.event_generate("<<Cut>>"))
        menu.add_command(label="Выделить всё",
                         command=lambda e=entry: (e.focus_set(), e.selection_range(0, "end")))
        menu.add_separator()
        menu.add_command(label="Очистить", command=lambda e=entry: e.delete(0, "end"))

        def popup(event, e=entry, m=menu):
            try:
                e.focus_set()
            except Exception:  # noqa: BLE001
                pass
            try:
                m.tk_popup(event.x_root, event.y_root)
            finally:
                m.grab_release()

        entry.bind("<Button-3>", popup)

        def ctrl_key(event, e=entry):
            # раскладка может быть русской: Ctrl+«в» приходит как Cyrillic_em,
            # поэтому ориентируемся ещё и на виртуальный код клавиши V (86)
            keysym = str(event.keysym).lower()
            if event.keycode == 86 or keysym in ("v", "cyrillic_em", "insert"):
                self._paste_entry(e)
                return "break"
            return None

        entry.bind("<Control-KeyPress>", ctrl_key)

    def _save_settings(self, cfg: dict | None = None) -> None:
        """Сохраняет настройки и последнюю открытую папку."""
        keys = ("engine", "gigaam_model", "model", "language", "formats", "timestamps", "diarize",
                "speakers", "max_speakers", "speaker_names", "output_dir", "summary", "last_dir",
                "cloud_api_key", "cloud_base_url", "check_model_updates", "wizard_done")
        src = cfg or self.cfg
        try:
            paths.save_config({**self.cfg, **{k: src[k] for k in keys if k in src}})
        except Exception:
            pass

    def _open_out(self) -> None:
        p = Path(self.out_var.get())
        p.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(p))  # type: ignore[attr-defined]
        except Exception:
            subprocess.Popen(["explorer", str(p)])

    # ------------------------------------------------------------- behaviour
    def _collect_cfg(self) -> dict:
        cfg = dict(self.cfg)
        kind, ident = self._selected_model()
        if kind == "cloud":
            engine, gigaam_model, model = "cloud", cfg.get("gigaam_model", ""), cfg.get("model", "large-v3")
        elif kind == "nemo":
            engine, gigaam_model, model = "nemo", "nemo-ru-ctc", cfg.get("model", "large-v3")
        elif kind == "gigaam":
            engine, gigaam_model, model = "gigaam", ident, cfg.get("model", "large-v3")
        else:
            engine, gigaam_model, model = "whisper", cfg.get("gigaam_model", ""), ident
        cfg.update({
            "engine": engine,
            "gigaam_model": gigaam_model,
            "model": model,
            "language": "auto",
            "formats": [f for f, v in self.fmt_vars.items() if v.get()] or ["txt"],
            "timestamps": bool(self.ts_var.get()),
            "diarize": bool(self.diar_var.get()) and self._diar_ready(),
            "speakers": 0,
            "max_speakers": int(self.cfg.get("max_speakers", 12) or 12),
            "speaker_names": "",
            "output_dir": self.out_var.get(),
            "summary": bool(self.summary_var.get()) and self._summary_ready(),
            # ключ хранится зашифрованным отдельно, в config.json его нет
            "cloud_api_key": "",
            "cloud_base_url": self.cloud_url_var.get().strip(),
            "check_model_updates": bool(self.upd_var.get()),
        })
        return cfg

    def _start(self) -> None:
        if self.worker and self.worker.is_alive():
            return
        if not self.files:
            messagebox.showwarning(TITLE, "Сначала добавьте файлы или папку.")
            return
        cfg = self._collect_cfg()
        if cfg["engine"] == "whisper":
            try:
                resolve_model(cfg["model"])
            except Exception as e:  # noqa: BLE001
                messagebox.showerror(TITLE, str(e))
                return
        elif cfg["engine"] == "nemo":
            if not paths.gigaam_ready("nemo-ru-ctc"):
                messagebox.showerror(TITLE, "Модель NeMo не установлена (models\\nemo_ru).\n"
                                            "Проверьте: transcribe.bat --check")
                return
        elif cfg["engine"] == "cloud":
            self._commit_cloud_key()
            if not (secure_key.has() or os.environ.get("DEEPSEEK_API_KEY")):
                messagebox.showerror(TITLE, "Для облачного распознавания укажите ключ API DeepSeek "
                                            "(вкладка «Настройки», поле «Ключ API DeepSeek»).")
                return
        elif not paths.gigaam_ready(cfg.get("gigaam_model")):
            messagebox.showerror(TITLE, "Модель GigaAM не установлена или не хватает библиотеки.\n"
                                        "Проверьте: transcribe.bat --check")
            return
        self._save_settings(cfg)
        self.cfg = cfg
        self.cancel_event.clear()
        self.start_btn.set_enabled(False)
        self.stop_btn.set_enabled(True)
        self.progress.configure(value=0)
        self.tabs.select(2)          # показываем журнал, чтобы был виден ход работы
        self.start_time = time.time()
        self._blink_stop()
        self.phase_label.configure(font=("Segoe UI", 12, "bold"), foreground=ui.TEXT)
        self.phase_var.set("Подготовка…")
        self.status_var.set("")
        self.elapsed_var.set("0:00")
        self.rate_var.set("")
        self._stage_reset()
        self._file_status = {f: "queued" for f in self.files}
        self._refresh_files()
        self._activity(True)
        self.worker = threading.Thread(target=self._run, args=(cfg,), daemon=True)
        self.worker.start()

    def _activity(self, running: bool) -> None:
        """«Живой» индикатор для этапов, где нет точного процента."""
        if running:
            if not self.activity.winfo_ismapped():
                self.activity.pack(fill="x", pady=(2, 0), before=self.status_label)
            try:
                self.activity.start(15)
            except Exception:
                pass
        else:
            try:
                self.activity.stop()
            except Exception:
                pass
            if self.activity.winfo_ismapped():
                self.activity.pack_forget()

    def _open_author(self) -> None:
        try:
            import webbrowser
            webbrowser.open("https://github.com/imorsh")
        except Exception:  # noqa: BLE001
            pass

    @staticmethod
    def _fmt_eta(seconds: float) -> str:
        total = max(0, int(round(seconds)))
        h, rem = divmod(total, 3600)
        m, s = divmod(rem, 60)
        if h:
            return f"{h}:{m:02d}:{s:02d}"
        return f"{m}:{s:02d}"

    def _update_rate(self) -> None:
        """Оставшееся время и скорость относительно длительности аудио."""
        try:
            total_audio = sum((self._durations.get(f, 0.0) or 0.0) for f in self.files)
            pct = float(self.progress["value"])
        except Exception:  # noqa: BLE001
            return
        if total_audio <= 0 or not self.start_time:
            self.rate_var.set("")
            return
        spent = max(1.0, time.time() - self.start_time)
        done_audio = total_audio * min(100.0, max(0.0, pct)) / 100.0
        speed = done_audio / spent
        if pct <= 0.5 or speed <= 0:
            self.rate_var.set("")
            return
        remaining = max(0.0, total_audio - done_audio)
        eta = remaining / speed
        self.rate_var.set(f"осталось ~{self._fmt_eta(eta)} · скорость ×{speed:.1f}")

    def _tick(self) -> None:
        if self.worker is not None and self.worker.is_alive() and self.start_time:
            spent = int(time.time() - self.start_time)
            self.elapsed_var.set(f"прошло {spent // 60}:{spent % 60:02d}")
            self._update_rate()
        self.after(1000, self._tick)

    def _stop(self) -> None:
        self.cancel_event.set()
        self.status_var.set("Останавливаю…")

    def _run(self, cfg: dict) -> None:
        q = self.queue
        files = list(self.files)
        out_dir = Path(cfg["output_dir"])

        def status(msg: str) -> None:
            q.put(("status", msg))

        try:
            pipe = Pipeline(cfg, on_status=status)
            pipe.preflight()
        except Exception as e:  # noqa: BLE001
            q.put(("error", f"Ошибка инициализации: {type(e).__name__}: {e}"))
            return

        total = len(files)
        ok = failed = 0
        for i, f in enumerate(files):
            if self.cancel_event.is_set():
                break
            dur = self._durations.get(f, 0.0) or 0.0
            head = f"\n[{i + 1}/{total}] {f.name}"
            if dur:
                head += f"  ·  {ui._fmt_duration(dur)}"
            q.put(("log", head))
            q.put(("file_start", i))

            def progress(frac: float, note: str, i=i) -> None:
                q.put(("progress", (i + frac) / total * 100, note, i + 1, total))

            def stage(number: int, count: int, title: str) -> None:
                q.put(("stage", number, count, title))

            try:
                res = pipe.process(f, out_dir, cfg["formats"],
                                   on_progress=progress, cancel_event=self.cancel_event,
                                   on_stage=stage)
                if res["outputs"]:
                    ok += 1
                    spk = f", спикеров: {res['speakers']}" if res.get("speakers") else ""
                    q.put(("log", f"   готово за {res['elapsed']:.1f} с, фрагментов: "
                                  f"{res['segments']}{spk}"))
                    for out in res["outputs"]:
                        q.put(("log", f"   → {Path(out).name}"))
                    q.put(("file_done", i, True))
                else:
                    q.put(("log", "   ! речь не найдена"))
                    ok += 1
                    q.put(("file_done", i, True))
            except Cancelled:
                q.put(("log", "   остановлено"))
                q.put(("file_done", i, "cancelled"))
                break
            except Exception as e:  # noqa: BLE001
                failed += 1
                q.put(("log", f"   ✗ {type(e).__name__}: {e}"))
                q.put(("file_done", i, False))
        q.put(("done", ok, failed))

    # ---------------------------------------------------------------- queue
    def _poll(self) -> None:
        drop = getattr(self, "_drop", None)
        if drop is not None and drop.pending:
            batches = drop.pending[:]
            drop.pending.clear()
            for paths in batches:
                try:
                    self._on_drop(paths)
                except Exception as e:  # noqa: BLE001
                    self._log(f"✗ ошибка обработки перетащенных файлов: {type(e).__name__}: {e}")
        try:
            while True:
                msg = self.queue.get_nowait()
                kind = msg[0]
                if kind == "status":
                    text = msg[1]
                    self.status_var.set(text)
                    # «сердцебиение» диаризации/резюме дублируем в журнал, чтобы процесс
                    # не выглядел зависшим, даже если смотреть только в журнал
                    if "прошло" in text:
                        self._log("   " + text)
                elif kind == "log":
                    self._log(msg[1])
                elif kind == "models_changed":
                    self._refresh_model_lists()
                    if getattr(self, "_models_list", None) is not None:
                        self._fill_models_list()
                    if self._wizard_exists() and getattr(self, "_wizard_downloading", False):
                        target = getattr(self, "_wizard_target", None)
                        if target and models.is_installed(target):
                            self._wizard_downloading = False
                            try:
                                self._wizard_progress_var.set(
                                    "Модель скачана — нажмите «Готово»")
                                self._wizard_next_btn.set_text("Готово")
                                self._wizard_next_btn.set_enabled(True)
                            except Exception:  # noqa: BLE001
                                pass
                elif kind == "models_progress":
                    pct, text = msg[1], msg[2]
                    bar = getattr(self, "_models_bar", None)
                    if bar is not None and bar.winfo_exists():
                        if pct is not None:
                            bar.configure(value=float(pct))
                        if text:
                            self._models_progress_var.set(text)
                    if text:
                        self.status_var.set(text)
                    wbar = getattr(self, "_wizard_bar", None)
                    if wbar is not None and wbar.winfo_exists():
                        if pct is not None:
                            wbar.configure(value=float(pct))
                        if text:
                            self._wizard_progress_var.set(text)
                elif kind == "models_done":
                    bar = getattr(self, "_models_bar", None)
                    if bar is not None and bar.winfo_exists():
                        bar.configure(value=100)
                        self._models_progress_var.set("Готово")
                    if getattr(self, "_wizard_downloading", False) and self._wizard_exists():
                        self._wizard_downloading = False
                        try:
                            self._wizard_progress_var.set(
                                "Не удалось скачать модель — проверьте интернет и повторите.")
                            self._wizard_next_btn.set_text("Повторить")
                            self._wizard_next_btn.set_enabled(True)
                        except Exception:  # noqa: BLE001
                            pass
                elif kind == "stage":
                    number, count, title = msg[1], msg[2], msg[3]
                    self.phase_var.set(f"Этап {number} из {count}: {title}")
                    self._log(f"▶ этап {number}/{count}: {title}")
                    self._stage_update(number, count, title)
                    # у этих этапов нет точного процента — включаем «живой» индикатор
                    self._activity(title in ("определение спикеров", "резюме встречи"))
                elif kind == "file_start":
                    index = msg[1]
                    self._file_status[self.files[index]] = "running"
                    self.file_rows.set_status(index, "running")
                    self._stage_reset()
                elif kind == "file_done":
                    index, result = msg[1], msg[2]
                    status = "done" if result is True else ("cancelled" if result == "cancelled" else "error")
                    self._file_status[self.files[index]] = status
                    self.file_rows.set_status(index, status)
                    if result is True:
                        self._stage_all_done()
                elif kind == "progress":
                    pct, note, idx, total = msg[1:]
                    self.progress.configure(value=pct)
                elif kind == "error":
                    self._log("✗ " + msg[1])
                    self._activity(False)
                    self.phase_var.set("Ошибка")
                    self.status_var.set("")
                    self.rate_var.set("")
                    messagebox.showerror(TITLE, msg[1])
                    self._reset_buttons()
                elif kind == "done":
                    ok, failed = msg[1], msg[2]
                    self.progress.configure(value=100 if failed == 0 and ok else self.progress["value"])
                    self._activity(False)
                    self.phase_var.set(f"Готово: успешно {ok}, ошибок {failed}")
                    if failed == 0:
                        self._stage_all_done()
                    try:
                        total_audio = sum(self._durations.get(f, 0.0) or 0.0 for f in self.files)
                        spent = max(1.0, (time.time() - (self.start_time or time.time())))
                        self.rate_var.set(f"скорость ×{total_audio / spent:.1f}"
                                          if total_audio > 0 else "")
                    except Exception:  # noqa: BLE001
                        pass
                    self._show_done(ok, failed)
                    self.status_var.set("")
                    self._log(f"\nИтого: успешно {ok}, ошибок {failed}")
                    self._reset_buttons()
        except queue.Empty:
            pass
        self.after(120, self._poll)

    def _reset_buttons(self) -> None:
        self.start_btn.set_enabled(True)
        self.stop_btn.set_enabled(False)
        self.start_time = None


def main() -> int:
    # DPI-осознанность НЕ объявляем: окно масштабирует сама Windows, как обычные
    # программы. С SetProcessDpiAwareness(1) при 225 % Tk видел экран 2880x1920
    # и рисовал окно в физических пикселях — оно казалось мельче остальных.
    paths.ensure_dirs()
    app = App()
    app.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
