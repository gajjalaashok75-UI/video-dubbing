"""
What a job left on disk, described once.

The pipeline writes more than a finished video: the dialogue track, the two
Demucs stems, a per-speaker isolated take, a voice reference, and the subtitle
and transcript exports. The studio could reach them only by constructing URLs
from memory, so in practice nobody looked at them, and a dub that went wrong
was debugged by opening a terminal.

This module is the single description of that set: one row per file, with its
size, its length, the stage that wrote it, and the URL that serves it. It reads
the job dictionary and the filesystem and nothing else - no models, no ffmpeg
unless the file is a video whose length is asked for, and no directory walking.
A file is listed because the job recorded it, never because it happens to be
next to the others.
"""

from __future__ import annotations

import os

import speakers as SPK

# The order groups appear in, so the interface does not have to invent one.
GROUP_ORDER = ["Deliverables", "Audio", "Stems", "Voice", "Text", "Source"]


def seconds_of(path: str) -> float | None:
    """How long a file plays for, or None when that cannot be measured.

    A missing ffprobe must not make the listing fail: an unknown length is a
    blank column, not an error page.
    """
    try:
        if path.lower().endswith(".wav"):
            import wave

            with wave.open(path, "rb") as w:
                return round(w.getnframes() / float(w.getframerate() or 1), 3)
        import av_sync

        info = av_sync.probe(path)
        return round(float(info["duration"]), 3) if info.get("duration") else None
    except Exception:                                        # noqa: BLE001
        return None


def rows(job: dict, job_id: str | None = None, *, seconds: bool = True) -> list:
    """
    One row per artifact that exists on disk.

    `job_id` comes from the request, not from the job: a project reloaded from
    disk carries no id of its own, and a URL built from `None` is a dead link.
    `seconds=False` skips the probe, which a listing does not need on every
    poll.
    """
    job_id = job_id or job.get("job_id")
    workdir = job.get("workdir") or ""
    out: list = []

    def add(key, label, group, kind, path, url, stage, note=None):
        if not path or not os.path.isfile(path):
            return
        try:
            size = os.path.getsize(path)
        except OSError:
            return
        out.append({
            "key": key, "label": label, "group": group, "kind": kind,
            "url": url,
            "download_url": f"{url}{'&' if '?' in url else '?'}download=1",
            "bytes": size,
            "seconds": seconds_of(path) if seconds else None,
            "stage": stage, "note": note,
        })

    add("output", "Final video", "Deliverables", "video",
        job.get("output_path"), f"/jobs/{job_id}/video", "uploading_result",
        note=job.get("subtitle_mode"))
    add("dialogue", "Dubbed dialogue", "Audio", "audio",
        job.get("dub_path"), f"/jobs/{job_id}/audio/dub", "assembling_dialogue")
    add("mixed", "Dub over preserved background", "Audio", "audio",
        job.get("mixed_path"), f"/jobs/{job_id}/artifact/mixed",
        "mixing_background")
    add("vocals", "Isolated vocals", "Stems", "audio",
        job.get("vocals_path"), f"/jobs/{job_id}/artifact/vocals",
        "separating_audio")
    add("background", "Background and effects", "Stems", "audio",
        job.get("background_path"), f"/jobs/{job_id}/artifact/background",
        "separating_audio")
    add("reference", "Voice reference", "Voice", "audio",
        job.get("reference_path"), f"/jobs/{job_id}/audio/reference",
        "selecting_reference")

    for entry in SPK.normalize_speakers(job.get("speakers")):
        label = entry.get("label")
        if not label:
            continue
        add(f"speaker:{label}", f"{label} - dubbed take", "Voice", "audio",
            os.path.join(workdir, "speakers", f"{label}.wav"),
            f"/jobs/{job_id}/artifact/speaker:{label}", "synthesizing_voice")

    add("source", "Source clip", "Source", "video",
        job.get("input_path"), f"/jobs/{job_id}/source", "extracting_audio")

    # Text is generated on request from the transcript, so there is no file to
    # measure. It is listed because the export exists, with no size, which is
    # what "generated on demand" looks like in a file list.
    text = []
    if job.get("segments"):
        text += [("source.srt", "Source subtitles (SRT)", "source.srt"),
                 ("transcript.txt", "Source transcript", "transcript.txt")]
    if job.get("translated_segments"):
        text += [("dub.srt", "Translated subtitles (SRT)", "dub.srt"),
                 ("dub.vtt", "Translated subtitles (VTT)", "dub.vtt"),
                 ("translation.txt", "Translated script", "translation.txt")]
    for key, label, kind in text:
        out.append({
            "key": key, "label": label, "group": "Text", "kind": "text",
            "url": f"/jobs/{job_id}/export/{kind}",
            "download_url": f"/jobs/{job_id}/export/{kind}",
            "bytes": None, "seconds": None,
            "stage": "translating" if key.startswith("dub") else "transcribing",
            "note": "generated on request",
        })

    # Stable: inside a group the pipeline order is kept, which reads better
    # than alphabetical ("Dubbed dialogue" before "Dub over preserved
    # background") and matches the order the stages ran in.
    out.sort(key=lambda r: GROUP_ORDER.index(r["group"])
             if r["group"] in GROUP_ORDER else 99)
    return out


def describe(job: dict, job_id: str | None = None) -> dict:
    """The payload the studio reads: the rows, and what they add up to."""
    items = rows(job, job_id)
    return {
        "job_id": job_id or job.get("job_id"),
        "kind": job.get("kind"),
        "artifacts": items,
        "total_bytes": sum(r["bytes"] or 0 for r in items),
        "groups": [g for g in GROUP_ORDER if any(r["group"] == g for r in items)],
    }
