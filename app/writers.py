"""Result writers: TXT, SRT, VTT, DOCX, JSON."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .merge import speaker_summary

SPEAKER_FALLBACK_RU = "Спикер"


def fmt_hms(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def srt_ts(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    ms = int(round((seconds - int(seconds)) * 1000))
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def vtt_ts(seconds: float) -> str:
    return srt_ts(seconds).replace(",", ".")


def make_speaker_labels(names: str | list[str] | None, speakers: list[str]) -> dict[str, str]:
    """Map SPEAKER_01 -> human readable label."""
    labels: dict[str, str] = {}
    custom: list[str] = []
    if isinstance(names, str):
        custom = [n.strip() for n in names.split(",") if n.strip()]
    elif isinstance(names, list):
        custom = [str(n).strip() for n in names if str(n).strip()]
    for i, spk in enumerate(speakers):
        if i < len(custom):
            labels[spk] = custom[i]
        else:
            labels[spk] = f"{SPEAKER_FALLBACK_RU} {i + 1}"
    return labels


def _ordered_speakers(segments: list[dict]) -> list[str]:
    seen: list[str] = []
    for s in segments:
        spk = s.get("speaker")
        if spk and spk not in seen:
            seen.append(spk)
    return seen


def build_meta(segments: list[dict], meta: dict) -> dict:
    speakers = _ordered_speakers(segments)
    labels = make_speaker_labels(meta.get("speaker_names"), speakers)
    stats = speaker_summary(segments)
    out = dict(meta)
    out["speakers"] = [{"id": s, "label": labels[s], "speech_seconds": round(stats.get(s, 0.0), 1)}
                       for s in speakers]
    out["created"] = datetime.now().strftime("%d.%m.%Y %H:%M")
    return out


# --------------------------------------------------------------------- plain
def write_txt(segments: list[dict], path: Path, meta: dict, labels: dict[str, str],
              with_timestamps: bool = True) -> None:
    lines: list[str] = []
    prev_speaker = None
    for seg in segments:
        spk = seg.get("speaker")
        label = labels.get(spk, "") if spk else ""
        if with_timestamps:
            stamp = f"[{fmt_hms(seg['start'])}] "
        else:
            stamp = ""
        prefix = f"{label}: " if label else ""
        if prev_speaker is not None and prev_speaker != spk:
            lines.append("")
        lines.append(f"{stamp}{prefix}{seg['text']}".rstrip())
        prev_speaker = spk
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_srt(segments: list[dict], path: Path, labels: dict[str, str],
              speakers_in_subs: bool = True) -> None:
    parts: list[str] = []
    for i, seg in enumerate(segments, 1):
        prefix = ""
        spk = seg.get("speaker")
        if speakers_in_subs and spk and spk in labels:
            prefix = f"{labels[spk]}: "
        parts.append(f"{i}\n{srt_ts(seg['start'])} --> {srt_ts(seg['end'])}\n{prefix}{seg['text']}\n")
    path.write_text("\n".join(parts), encoding="utf-8")


def write_vtt(segments: list[dict], path: Path, labels: dict[str, str],
              speakers_in_subs: bool = True) -> None:
    parts: list[str] = ["WEBVTT", ""]
    for seg in segments:
        prefix = ""
        spk = seg.get("speaker")
        if speakers_in_subs and spk and spk in labels:
            prefix = f"<v {labels[spk]}>"
        parts.append(f"{vtt_ts(seg['start'])} --> {vtt_ts(seg['end'])}")
        parts.append(f"{prefix}{seg['text']}")
        parts.append("")
    path.write_text("\n".join(parts), encoding="utf-8")


def write_json(segments: list[dict], path: Path, meta: dict, labels: dict[str, str]) -> None:
    data = {
        "file": meta.get("file"),
        "transcribed_at": meta.get("created"),
        "duration_seconds": round(float(meta.get("duration", 0.0)), 1),
        "language": meta.get("language"),
        "model": meta.get("model"),
        "device": meta.get("device"),
        "speakers": meta.get("speakers", []),
        "segments": [
            {
                "start": seg["start"],
                "end": seg["end"],
                "speaker_id": seg.get("speaker"),
                "speaker": labels.get(seg.get("speaker") or "", None),
                "text": seg["text"],
            }
            for seg in segments
        ],
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _add_summary_section(doc, summary: str) -> None:
    """Insert a Markdown-ish summary as formatted DOCX paragraphs."""
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Pt, RGBColor

    head = doc.add_heading("Резюме встречи", level=2)
    head.alignment = WD_ALIGN_PARAGRAPH.LEFT
    for raw in summary.splitlines():
        line = raw.rstrip()
        if not line.strip():
            continue
        if line.startswith("#"):
            level = min(3, max(2, line.count("#") + 1))
            doc.add_heading(line.lstrip("#").strip(), level=level)
        elif line.lstrip().startswith(("-", "*")):
            item = line.lstrip()[1:].strip()
            p = doc.add_paragraph(style="List Bullet")
            p.add_run(item)
        else:
            p = doc.add_paragraph()
            run = p.add_run(line)
            run.font.size = Pt(10.5)
    doc.add_page_break()


# ---------------------------------------------------------------------- docx
def write_docx(segments: list[dict], path: Path, meta: dict, labels: dict[str, str],
               summary: str | None = None, with_timestamps: bool = True) -> None:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Pt, RGBColor

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    title = doc.add_heading(Path(str(meta.get("file", "transcript"))).stem, level=1)
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT

    info = doc.add_paragraph()
    info_run = info.add_run(
        f"{meta.get('created', '')} · длительность {fmt_hms(meta.get('duration', 0))} · "
        f"модель {Path(str(meta.get('model', ''))).name} ({meta.get('device', '')})"
    )
    info_run.italic = True
    info_run.font.size = Pt(9)
    info_run.font.color.rgb = RGBColor(0x66, 0x66, 0x66)

    if meta.get("speakers"):
        sp = doc.add_paragraph()
        sp_run = sp.add_run("Спикеры: " + ", ".join(
            f"{s['label']} ({fmt_hms(s['speech_seconds'])})" for s in meta["speakers"]))
        sp_run.font.size = Pt(9)
        sp_run.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
    doc.add_paragraph()

    if summary:
        _add_summary_section(doc, summary)
        doc.add_heading("Расшифровка", level=2)

    for seg in segments:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(6)
        spk = seg.get("speaker")
        if spk and spk in labels:
            r = p.add_run(f"{labels[spk]}  ")
            r.bold = True
        if with_timestamps:
            r = p.add_run(f"[{fmt_hms(seg['start'])}]  ")
            r.font.size = Pt(8)
            r.font.color.rgb = RGBColor(0x88, 0x88, 0x88)
        p.add_run(seg["text"])

    doc.core_properties.title = Path(str(meta.get("file", "transcript"))).stem
    doc.save(str(path))


def write_all(segments: list[dict], meta: dict, out_base: Path, formats: list[str],
              speakers_in_subs: bool = True, summary: str | None = None,
              with_timestamps: bool = True) -> list[Path]:
    meta = build_meta(segments, meta)
    labels = make_speaker_labels(meta.get("speaker_names"), [s["id"] for s in meta["speakers"]])
    written: list[Path] = []
    for fmt in formats:
        fmt = fmt.lower().strip()
        if fmt == "txt":
            p = out_base.with_suffix(".txt")
            write_txt(segments, p, meta, labels, with_timestamps=with_timestamps)
        elif fmt == "srt":
            p = out_base.with_suffix(".srt")
            write_srt(segments, p, labels, speakers_in_subs)
        elif fmt == "vtt":
            p = out_base.with_suffix(".vtt")
            write_vtt(segments, p, labels, speakers_in_subs)
        elif fmt == "docx":
            p = out_base.with_suffix(".docx")
            write_docx(segments, p, meta, labels, summary=summary,
                       with_timestamps=with_timestamps)
        elif fmt == "json":
            p = out_base.with_suffix(".json")
            write_json(segments, p, meta, labels)
        else:
            continue
        written.append(p)
    return written
