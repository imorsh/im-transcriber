"""Виджеты и палитра светлой темы «Fluent Light» (вариант A) для окна Tkinter."""
from __future__ import annotations

import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

# ------------------------------------------------------------------ палитра
BG = "#f3f3f3"
CARD = "#ffffff"
BORDER = "#e2e2e2"
TEXT = "#1b1b1b"
MUTED = "#5f6368"
ACCENT = "#0067c0"
ACCENT_HOVER = "#005a9e"
ON_ACCENT = "#ffffff"
LOCAL_COLOR = "#1b7f3b"
DANGER = "#c42b1c"
WARN = "#b26a00"
BTN_BORDER = "#cfcfcf"
BTN_HOVER = "#f5f5f5"
BTN_DISABLED_BG = "#f0f0f0"
BTN_DISABLED_FG = "#9a9a9a"
CHIP_BG = {"queued": "#eff4fa", "running": "#fff4ce", "done": "#e6f4ea",
           "error": "#fde7e9", "cancelled": "#eeeeee"}
CHIP_FG = {"queued": "#2c5a85", "running": "#8a5a00", "done": "#107c41",
           "error": "#c42b1c", "cancelled": "#666666"}
CHIP_TEXT = {"queued": "в очереди", "running": "в работе", "done": "готово",
             "error": "ошибка", "cancelled": "остановлено"}


def rounded_points(x1: float, y1: float, r: float) -> list[float]:
    """Точки сглаженного прямоугольника (0,0)-(x1,y1) со скруглением r."""
    r = max(0.0, min(r, x1 / 2, y1 / 2))
    return [
        0 + r, 0, 0 + r, 0, x1 - r, 0, x1 - r, 0, x1, 0, x1, 0 + r,
        x1, 0 + r, x1, y1 - r, x1, y1 - r, x1, y1, x1 - r, y1, x1 - r, y1,
        0 + r, y1, 0 + r, y1, 0, y1, 0, y1 - r, 0, y1 - r, 0, 0 + r, 0, 0 + r,
    ]


def apply_styles(root: tk.Misc) -> None:
    """Светлая тема: clam + цвета Fluent Light."""
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except Exception:  # noqa: BLE001
        pass
    style.configure(".", background=BG, foreground=TEXT, bordercolor=BORDER,
                    lightcolor=CARD, darkcolor=CARD, focuscolor=ACCENT)
    style.configure("TFrame", background=BG)
    style.configure("TLabel", background=BG, foreground=TEXT)
    style.configure("Muted.TLabel", background=BG, foreground=MUTED)
    style.configure("TButton", background=CARD, foreground=TEXT,
                    bordercolor=BTN_BORDER, lightcolor=CARD, darkcolor=CARD,
                    focuscolor=ACCENT, padding=(12, 6), relief="flat")
    style.map("TButton",
              background=[("active", BTN_HOVER), ("disabled", BTN_DISABLED_BG)],
              foreground=[("disabled", BTN_DISABLED_FG)])
    style.configure("Accent.TButton", background=ACCENT, foreground=ON_ACCENT,
                    bordercolor=ACCENT, lightcolor=ACCENT, darkcolor=ACCENT,
                    padding=(14, 6), relief="flat")
    style.map("Accent.TButton",
              background=[("active", ACCENT_HOVER), ("disabled", "#9bc4e4")],
              foreground=[("disabled", "#ffffff")])
    style.configure("Card.TButton", background=CARD, foreground=TEXT,
                    bordercolor=BTN_BORDER, lightcolor=CARD, darkcolor=CARD,
                    padding=(12, 5), relief="flat")
    style.map("Card.TButton",
              background=[("active", BTN_HOVER), ("disabled", BTN_DISABLED_BG)],
              foreground=[("disabled", BTN_DISABLED_FG)])
    style.configure("TCheckbutton", background=BG, foreground=TEXT, focuscolor=ACCENT, padding=(0, 1))
    style.configure("Card.TCheckbutton", background=CARD, foreground=TEXT, focuscolor=ACCENT)
    style.configure("Card.TRadiobutton", background=CARD, foreground=TEXT, focuscolor=ACCENT)
    style.configure("TCombobox", fieldbackground=CARD, background=CARD, foreground=TEXT,
                    bordercolor=BTN_BORDER, lightcolor=CARD, darkcolor=CARD,
                    arrowcolor=MUTED, selectbackground=CARD, selectforeground=TEXT,
                    padding=2)
    style.map("TCombobox",
              fieldbackground=[("readonly", CARD), ("disabled", "#f0f0f0")],
              foreground=[("disabled", BTN_DISABLED_FG)],
              selectbackground=[("readonly", CARD)], selectforeground=[("readonly", TEXT)],
              background=[("active", CARD)])
    style.configure("TEntry", fieldbackground=CARD, foreground=TEXT, bordercolor=BTN_BORDER,
                    lightcolor=CARD, darkcolor=CARD, padding=2, insertcolor=TEXT)
    style.map("TEntry", fieldbackground=[("disabled", "#f0f0f0")])
    style.configure("TSpinbox", fieldbackground=CARD, foreground=TEXT,
                    bordercolor=BTN_BORDER, lightcolor=CARD, darkcolor=CARD,
                    arrowcolor=MUTED, padding=2)
    style.map("TSpinbox", fieldbackground=[("disabled", "#f0f0f0")])
    style.configure("TNotebook", background=BG, bordercolor=BORDER,
                    lightcolor=BG, darkcolor=BG, tabmargins=(0, 4, 0, 0))
    style.configure("TNotebook.Tab", background=BG, foreground=MUTED,
                    padding=(16, 7), bordercolor=BG, lightcolor=BG, darkcolor=BG)
    style.map("TNotebook.Tab",
              background=[("selected", CARD)],
              foreground=[("selected", TEXT)],
              lightcolor=[("selected", CARD)])
    style.configure("Horizontal.TProgressbar", troughcolor="#e5e5e5",
                    background=ACCENT, bordercolor="#e5e5e5", lightcolor=ACCENT,
                    darkcolor=ACCENT, thickness=9)
    style.configure("TScrollbar", background="#c8c8c8", troughcolor=BG,
                    bordercolor=BG, lightcolor="#c8c8c8", darkcolor="#c8c8c8",
                    arrowcolor=MUTED, gripcount=0, arrowsize=11)
    style.map("TScrollbar", background=[("active", "#a8a8a8")])


class Card(tk.Canvas):
    """Белая карточка со скруглёнными углами; содержимое кладём в .body."""

    def __init__(self, master: tk.Misc, *, bg: str = BG, fill: str = CARD,
                 border: str = BORDER, radius: int = 10, padding: int = 14, **kw) -> None:
        super().__init__(master, bg=bg, highlightthickness=0, bd=0, **kw)
        self._fill, self._border, self._radius, self._padding = fill, border, radius, padding
        self.body = tk.Frame(self, bg=fill)
        self._win = self.create_window(padding, padding, anchor="nw", window=self.body)
        self._shape: int | None = None
        self.bind("<Configure>", self._on_configure)
        self.body.bind("<Configure>", self._on_body)

    def _on_configure(self, event) -> None:  # noqa: ANN001
        width = max(1, event.width - 2 * self._padding)
        self.itemconfigure(self._win, width=width)
        self._redraw(event.width, self.winfo_height())

    def _on_body(self, _event=None) -> None:  # noqa: ANN001
        height = self.body.winfo_reqheight() + 2 * self._padding
        if abs(self.winfo_reqheight() - height) > 1:
            self.configure(height=height)
        self._redraw(self.winfo_width(), height)

    def _redraw(self, width: int, height: int) -> None:
        if width <= 4 or height <= 4:
            return
        if self._shape is None:
            self._shape = self.create_polygon(
                rounded_points(width - 1, height - 1, self._radius), smooth=True,
                fill=self._fill, outline=self._border, width=1)
        else:
            self.coords(self._shape, *rounded_points(width - 1, height - 1, self._radius))
        self.tag_lower(self._shape)


class RoundButton(tk.Canvas):
    """Кнопка со скруглёнными углами (Fluent): normal / accent / link."""

    def __init__(self, master: tk.Misc, text: str, command, *, kind: str = "normal",
                 height: int = 34, padx: int = 14, radius: int = 8, **kw) -> None:
        try:
            parent_bg = master.cget("bg")
        except Exception:  # noqa: BLE001
            parent_bg = BG
        super().__init__(master, bg=parent_bg, highlightthickness=0, bd=0, **kw)
        self._kind = kind
        self._command = command
        self._enabled = True
        self._hover = False
        self._text = text
        self._padx = padx
        self._radius = radius
        self._height = height
        self._font = tkfont.nametofont("TkDefaultFont")
        self._shape: int | None = None
        self._label: int | None = None
        self._apply_size()
        self.bind("<Configure>", lambda _e: self._draw())
        self.bind("<Enter>", self._enter)
        self.bind("<Leave>", self._leave)
        self.bind("<Button-1>", self._press)
        self.bind("<ButtonRelease-1>", self._release)
        self.configure(cursor="hand2", takefocus=1)

    def _apply_size(self) -> None:
        width = int(self._font.measure(self._text)) + 2 * self._padx
        self.configure(width=width, height=self._height)

    def _colors(self) -> tuple[str, str, str]:
        if not self._enabled:
            return BTN_DISABLED_BG, BTN_DISABLED_FG, "#dcdcdc"
        if self._kind == "accent":
            return (ACCENT_HOVER if self._hover else ACCENT), ON_ACCENT, ACCENT_HOVER
        return (BTN_HOVER if self._hover else CARD), TEXT, BTN_BORDER

    def _draw(self) -> None:
        width, height = self.winfo_width(), self.winfo_height()
        if width <= 2 or height <= 2:
            return
        fill, fg, border = self._colors()
        if self._shape is None:
            self._shape = self.create_polygon(
                rounded_points(width - 1, height - 1, self._radius), smooth=True,
                fill=fill, outline=border, width=1)
            self._label = self.create_text(width / 2, height / 2, text=self._text,
                                           font=self._font, fill=fg)
        else:
            self.coords(self._shape, *rounded_points(width - 1, height - 1, self._radius))
            self.itemconfigure(self._shape, fill=fill, outline=border)
            self.itemconfigure(self._label, text=self._text, font=self._font, fill=fg)
            self.coords(self._label, width / 2, height / 2)

    def _enter(self, _event) -> None:
        self._hover = True
        self._draw()

    def _leave(self, _event) -> None:
        self._hover = False
        self._draw()

    def _press(self, _event) -> None:
        pass

    def _release(self, event) -> None:
        if not self._enabled:
            return
        if 0 <= event.x <= self.winfo_width() and 0 <= event.y <= self.winfo_height():
            if self._command:
                self._command()

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)
        self.configure(cursor="hand2" if enabled else "arrow")
        self._draw()

    def set_text(self, text: str) -> None:
        self._text = text
        self._apply_size()
        self._draw()


class DropHint(tk.Canvas):
    """Пунктирная зона «перетащите файлы сюда»."""

    def __init__(self, master: tk.Misc, text: str) -> None:
        super().__init__(master, bg=CARD, highlightthickness=0, bd=0, height=46)
        self._text = text
        self.bind("<Configure>", lambda _e: self._draw())
        self._drawn = False

    def _draw(self) -> None:
        w, h = self.winfo_width(), self.winfo_height()
        if w <= 4 or h <= 4:
            return
        if not self._drawn:
            self.create_rectangle(2, 2, w - 2, h - 2, dash=(6, 4), outline="#bdbdbd", width=2)
            self.create_text(w / 2, h / 2, text=self._text, fill=MUTED,
                             font=tkfont.nametofont("TkDefaultFont"))
            self._drawn = True
        else:
            self.coords(self.find_all()[0], 2, 2, w - 2, h - 2)
            self.coords(self.find_all()[1], w / 2, h / 2)


class FileRows(tk.Frame):
    """Список файлов строками: имя, длительность, статус-чип, «открыть», «×»."""

    def __init__(self, master: tk.Misc, on_open, on_remove) -> None:
        super().__init__(master, bg=CARD)
        self._on_open = on_open
        self._on_remove = on_remove
        self._rows: list[dict] = []
        self.canvas = tk.Canvas(self, bg=CARD, highlightthickness=0, bd=0, height=150)
        self.vbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.vbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.vbar.pack(side="right", fill="y")
        self.body = tk.Frame(self.canvas, bg=CARD)
        self._win = self.canvas.create_window((0, 0), window=self.body, anchor="nw")
        self.body.bind("<Configure>",
                       lambda _e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>",
                         lambda e: self.canvas.itemconfigure(self._win, width=e.width))
        self.canvas.bind("<Enter>", lambda _e: self.canvas.bind_all("<MouseWheel>", self._wheel))
        self.canvas.bind("<Leave>", lambda _e: self.canvas.unbind_all("<MouseWheel>"))
        self._font = tkfont.nametofont("TkDefaultFont")
        self._small = self._font.copy()
        self._small.configure(size=max(8, int(self._font.cget("size")) - 2))

    def _wheel(self, event) -> None:  # noqa: ANN001
        self.canvas.yview_scroll(int(-event.delta / 120), "units")

    def set_files(self, items: list[tuple]) -> None:
        """items: [(path, duration_seconds, status)]"""
        for child in self.body.winfo_children():
            child.destroy()
        self._rows = []
        for index, (path, duration, status) in enumerate(items):
            row = tk.Frame(self.body, bg=CARD)
            row.pack(fill="x")
            if index:
                tk.Frame(row, bg="#efefef", height=1).pack(fill="x", side="top")
            inner = tk.Frame(row, bg=CARD)
            inner.pack(fill="x", padx=10, pady=7)
            name = tk.Label(inner, text=path.name, bg=CARD, fg=TEXT,
                            font=self._font, anchor="w")
            name.pack(side="left")
            close = tk.Label(inner, text="×", bg=CARD, fg=MUTED, cursor="hand2",
                             font=self._small, padx=6)
            close.pack(side="right")
            close.bind("<Button-1>", lambda _e, i=index: self._on_remove(i))
            open_link = tk.Label(inner, text="открыть", bg=CARD, fg=ACCENT, cursor="hand2",
                                 font=self._small, padx=6)
            open_link.pack(side="right")
            open_link.bind("<Button-1>", lambda _e, i=index: self._on_open(i))
            dur_text = _fmt_duration(duration)
            dur = tk.Label(inner, text=dur_text, bg=CARD, fg=MUTED, font=self._small, padx=8)
            dur.pack(side="right")
            chip = tk.Label(inner, text=CHIP_TEXT.get(status, status),
                            bg=CHIP_BG.get(status, CHIP_BG["queued"]),
                            fg=CHIP_FG.get(status, CHIP_FG["queued"]),
                            font=self._small, padx=8, pady=1)
            chip.pack(side="right", padx=4)
            self._rows.append({"frame": row, "name": name, "chip": chip, "dur": dur,
                               "open": open_link, "close": close})

    def set_status(self, index: int, status: str) -> None:
        if 0 <= index < len(self._rows):
            chip = self._rows[index]["chip"]
            chip.configure(text=CHIP_TEXT.get(status, status),
                           bg=CHIP_BG.get(status, CHIP_BG["queued"]),
                           fg=CHIP_FG.get(status, CHIP_FG["queued"]))

    def refresh_width(self) -> None:
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))


def _fmt_duration(seconds: float) -> str:
    if not seconds or seconds <= 0:
        return ""
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"
