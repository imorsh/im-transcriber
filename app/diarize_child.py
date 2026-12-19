"""Сегментация спикеров в отдельном процессе.

Запускается из :func:`app.diarize._base_turns_isolated` как
``python -m app.diarize_child <npy> <seg_model> <embed_model> <threads> <clusters> <out.json>``.

Нужен потому, что sherpa-onnx держит GIL всё время работы: из другого потока не
обновляются ни прогресс, ни интерфейс, и обработка выглядит зависшей.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str]) -> int:
    npy, seg_model, embed_model, threads, clusters, out = argv
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from app.diarize import _base_turns

    samples = np.asarray(np.load(npy, mmap_mode="r"))
    turns = _base_turns(samples, seg_model, embed_model, int(threads), int(clusters))
    Path(out).write_text(json.dumps(turns, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
