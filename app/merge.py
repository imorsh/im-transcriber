"""Merge ASR segments with speaker turns: split at speaker changes, join same-speaker runs."""
from __future__ import annotations


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _best_speaker(t0: float, t1: float, turns: list[dict], fallback: str | None = None,
                  max_gap: float = 2.0) -> str | None:
    """Speaker with the largest overlap; if the word falls into a VAD gap, take the
    nearest turn within ``max_gap`` seconds (0 disables gap filling)."""
    best, best_len = None, 0.0
    for tr in turns:
        ov = _overlap(t0, t1, tr["start"], tr["end"])
        if ov > best_len:
            best, best_len = tr["speaker"], ov
    if best is not None:
        return best
    if max_gap <= 0:
        return fallback
    nearest, nearest_dist = None, max_gap
    for tr in turns:
        if t1 <= tr["start"]:
            dist = tr["start"] - t1
        elif t0 >= tr["end"]:
            dist = t0 - tr["end"]
        else:
            dist = 0.0
        if dist < nearest_dist:
            nearest, nearest_dist = tr["speaker"], dist
    return nearest or fallback


def split_by_speaker(segments: list[dict], turns: list[dict]) -> list[dict]:
    """Assign speakers to words, filling gaps from neighbouring words, then split."""
    if not turns:
        return [dict(s, speaker=None) for s in segments]

    # 1. flatten words: [segment_index, word, speaker-or-None]
    flat: list[list] = []
    for si, seg in enumerate(segments):
        words = seg.get("words") or []
        if words:
            for w in words:
                flat.append([si, w, _best_speaker(float(w["start"]), float(w["end"]), turns, max_gap=0.0)])
        else:
            spk = _best_speaker(seg["start"], seg["end"], turns)
            flat.append([si, {"start": seg["start"], "end": seg["end"], "word": seg["text"]}, spk])

    # 2. fill words that fell into diarization gaps using neighbour words
    for i, item in enumerate(flat):
        if item[2]:
            continue
        w = item[1]
        nxt = next((j for j in range(i + 1, len(flat)) if flat[j][2]), None)
        prv = next((j for j in range(i - 1, -1, -1) if flat[j][2]), None)
        spk = None
        if nxt is not None and float(flat[nxt][1]["start"]) - float(w["end"]) <= 2.0:
            spk = flat[nxt][2]      # слово относится к следующей реплике
        elif prv is not None and float(w["start"]) - float(flat[prv][1]["end"]) <= 2.0:
            spk = flat[prv][2]
        elif prv is not None:
            spk = flat[prv][2]
        elif nxt is not None:
            spk = flat[nxt][2]
        item[2] = spk

    # 3. regroup per original ASR segment, splitting on speaker change
    by_seg: dict[int, list] = {}
    for si, w, spk in flat:
        by_seg.setdefault(si, []).append((w, spk))
    out: list[dict] = []
    for si in sorted(by_seg):
        groups: list[dict] = []
        for w, spk in by_seg[si]:
            ws, we = float(w["start"]), float(w["end"])
            text = w.get("word", "")
            if groups and groups[-1]["speaker"] == spk:
                g = groups[-1]
                g["end"] = we
                g["text"] += text
            else:
                groups.append({"speaker": spk, "start": ws, "end": we, "text": text})
        for g in groups:
            text = g["text"].strip()
            if not text:
                continue
            out.append({
                "start": round(g["start"], 2),
                "end": round(g["end"], 2),
                "speaker": g["speaker"],
                "text": text,
            })
    return out


def merge_short(segments: list[dict], max_gap: float = 0.7, max_dur: float = 15.0,
                max_chars: int = 240) -> list[dict]:
    """Join neighbouring segments of the same speaker into readable paragraphs / subtitle cues."""
    merged: list[dict] = []
    for seg in segments:
        if merged:
            prev = merged[-1]
            gap = seg["start"] - prev["end"]
            same = prev.get("speaker") == seg.get("speaker")
            fits = ((seg["end"] - prev["start"]) <= max_dur
                    and len(prev["text"]) + len(seg["text"]) + 1 <= max_chars)
            if same and gap <= max_gap and fits:
                joiner = " " if prev["text"] and not prev["text"].endswith((" ", "-")) else ""
                prev["text"] = f"{prev['text']}{joiner}{seg['text']}".strip()
                prev["end"] = seg["end"]
                continue
        merged.append(dict(seg))
    return merged


def speaker_summary(segments: list[dict]) -> dict[str, float]:
    """Total speech seconds per speaker."""
    out: dict[str, float] = {}
    for s in segments:
        spk = s.get("speaker") or "—"
        out[spk] = out.get(spk, 0.0) + max(0.0, s["end"] - s["start"])
    return dict(sorted(out.items()))
