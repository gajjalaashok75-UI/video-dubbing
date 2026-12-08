"""
The artifact listing, and the stage list that has to agree with it.

Two things are being protected here.

The listing: every file the pipeline wrote is reachable from the studio, and
nothing that does not exist is claimed. A row appears because the job recorded
a path that is still on disk, never because a directory happened to contain a
file with the right name.

The stages: a text-only run must not report that it synthesized a voice. The
stage list is the one place a user learns what a render actually did, and a
stage marked "done" that never ran is the same class of defect as a warning
that was never shown.

No models, no network, no GPU.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
import wave

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "engine"))

import artifacts  # noqa: E402
import run_summary as RS  # noqa: E402


def wav(path, seconds=1.0, sr=16000):
    """A real (silent) WAV, so size and length are measured rather than faked."""
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"\x00\x00" * int(seconds * sr))
    return path


class ArtifactListing(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = self.dir.name
        self.work = os.path.join(self.root, "work")
        os.makedirs(os.path.join(self.work, "speakers"))

    def path(self, name):
        return os.path.join(self.root, name)

    def job(self, **kw):
        job = {"job_id": "job-1", "kind": "dub", "workdir": self.work}
        job.update(kw)
        return job

    def keys(self, rows):
        return [r["key"] for r in rows]

    def test_a_dub_lists_its_deliverables_and_its_working_files(self):
        job = self.job(
            input_path=wav(self.path("in.wav")),
            output_path=wav(self.path("out.wav")),
            dub_path=wav(self.path("dub.wav")),
            mixed_path=wav(self.path("mixed.wav")),
            vocals_path=wav(self.path("vocals.wav")),
            background_path=wav(self.path("bg.wav")),
            reference_path=wav(self.path("ref.wav")),
            segments=[{"start": 0, "end": 1, "text": "hi"}],
            translated_segments=["नमस्ते"],
        )
        rows = artifacts.rows(job)
        self.assertEqual(
            self.keys(rows),
            ["output", "dialogue", "mixed", "vocals", "background",
             "reference", "source.srt", "transcript.txt",
             "dub.srt", "dub.vtt", "translation.txt", "source"],
        )
        output = next(r for r in rows if r["key"] == "output")
        self.assertEqual(output["group"], "Deliverables")
        self.assertEqual(output["url"], "/jobs/job-1/video")
        self.assertEqual(output["download_url"], "/jobs/job-1/video?download=1")
        self.assertGreater(output["bytes"], 0)
        self.assertAlmostEqual(output["seconds"], 1.0, places=2)

    def test_a_file_that_is_gone_is_not_listed(self):
        job = self.job(
            input_path=wav(self.path("in.wav")),
            output_path=self.path("never-written.wav"),
            dub_path=self.path("also-gone.wav"),
        )
        self.assertEqual(self.keys(artifacts.rows(job)), ["source"])

    def test_a_recorded_path_that_is_a_directory_is_not_listed(self):
        job = self.job(output_path=self.root)
        self.assertEqual(artifacts.rows(job), [])

    def test_text_exports_are_listed_without_a_size(self):
        job = self.job(segments=[{"start": 0, "end": 1, "text": "hi"}],
                       translated_segments=["नमस्ते"])
        text = [r for r in artifacts.rows(job) if r["kind"] == "text"]
        self.assertEqual(len(text), 5)
        for row in text:
            self.assertIsNone(row["bytes"])
            self.assertIn("/export/", row["url"])
            self.assertEqual(row["download_url"], row["url"])

    def test_a_transcription_only_run_has_no_translated_exports(self):
        job = self.job(kind="subtitles", segments=[{"start": 0, "end": 1}])
        keys = self.keys(artifacts.rows(job))
        self.assertIn("source.srt", keys)
        self.assertNotIn("dub.srt", keys)

    def test_per_speaker_takes_are_listed_when_they_were_written(self):
        job = self.job(speakers=[
            {"label": "SPEAKER_00", "reference": {"path": "x"}},
            {"label": "SPEAKER_01", "reference": {"path": "y"}},
        ])
        wav(os.path.join(self.work, "speakers", "SPEAKER_00.wav"))
        rows = artifacts.rows(job)
        self.assertIn("speaker:SPEAKER_00", self.keys(rows))
        # The second speaker's take was never written, so it is not claimed.
        self.assertNotIn("speaker:SPEAKER_01", self.keys(rows))

    def test_groups_are_reported_in_a_stable_order(self):
        job = self.job(
            input_path=wav(self.path("in.wav")),
            output_path=wav(self.path("out.wav")),
            dub_path=wav(self.path("dub.wav")),
            segments=[{"start": 0, "end": 1}],
        )
        described = artifacts.describe(job)
        self.assertEqual(described["groups"],
                         ["Deliverables", "Audio", "Text", "Source"])
        self.assertEqual(described["total_bytes"],
                         sum(r["bytes"] or 0 for r in described["artifacts"]))

    def test_the_listing_survives_a_file_with_no_readable_length(self):
        job = self.job(output_path=wav(self.path("out.wav")))
        rows = artifacts.rows(job, seconds=False)
        self.assertIsNone(rows[0]["seconds"])


class StageHonesty(unittest.TestCase):
    def states(self, job):
        return {row["key"]: row["state"] for row in RS.stage_rows(job)}

    def test_a_text_only_run_does_not_claim_to_have_spoken(self):
        job = {"job_id": "j", "kind": "subtitles_translated", "status": "done",
               "segments": [{"start": 0, "end": 1, "text": "hi"}],
               "translated_segments": ["नमस्ते"]}
        states = self.states(job)
        for key in ("synthesizing_voice", "assembling_dialogue",
                    "selecting_reference", "verifying", "uploading_result"):
            self.assertEqual(states[key], "skipped", key)
        self.assertEqual(states["translating"], "done")
        self.assertEqual(states["transcribing"], "done")

    def test_a_transcription_only_run_does_not_claim_to_have_translated(self):
        job = {"job_id": "j", "kind": "subtitles", "status": "done",
               "segments": [{"start": 0, "end": 1, "text": "hi"}]}
        states = self.states(job)
        self.assertEqual(states["translating"], "skipped")
        self.assertEqual(states["synthesizing_voice"], "skipped")

    def test_a_dub_still_reports_every_stage_as_done(self):
        job = {"job_id": "j", "kind": "dub", "status": "done",
               "segments": [{"start": 0, "end": 1, "text": "hi"}],
               "translated_segments": ["नमस्ते"],
               "dub_path": "/tmp/dub.wav",
               "output_path": "/tmp/out.mp4",
               "reference": {"path": "/tmp/ref.wav"},
               "speakers": [{"label": "SPEAKER_00",
                             "reference": {"path": "/tmp/ref.wav"}}],
               "filed_at": "now"}
        states = self.states(job)
        for key in ("translating", "synthesizing_voice",
                    "assembling_dialogue", "selecting_reference",
                    "uploading_result"):
            self.assertEqual(states[key], "done", key)

    def test_a_text_only_run_does_not_warn_about_a_voice_it_never_made(self):
        job = {"job_id": "j", "kind": "subtitles_translated", "status": "done",
               "segments": [{"start": 0, "end": 1}]}
        said = " ".join(RS.warnings(job))
        self.assertNotIn("one voice", said)
        row = next(r for r in RS.stage_rows(job) if r["key"] == "diarizing")
        self.assertEqual(row["state"], "skipped")
        separation = next(r for r in RS.stage_rows(job)
                          if r["key"] == "separating_audio")
        self.assertEqual(separation["state"], "skipped")
        self.assertIn("not needed", separation["detail"])

    def test_a_dub_without_diarization_still_says_it_is_one_voice(self):
        job = {"job_id": "j", "kind": "dub", "status": "done",
               "segments": [{"start": 0, "end": 1}], "speakers": []}
        said = " ".join(RS.warnings(job))
        self.assertIn("one voice", said)
        row = next(r for r in RS.stage_rows(job) if r["key"] == "diarizing")
        self.assertEqual(row["state"], "fallback")

    def test_a_skipped_stage_says_which_kind_did_not_need_it(self):
        job = {"job_id": "j", "kind": "subtitles_translated", "status": "done",
               "segments": [{"start": 0, "end": 1}]}
        row = next(r for r in RS.stage_rows(job)
                   if r["key"] == "synthesizing_voice")
        self.assertIn("subtitles_translated", row["detail"])


if __name__ == "__main__":
    unittest.main()
