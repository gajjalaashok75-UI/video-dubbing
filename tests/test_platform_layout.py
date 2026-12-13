"""
The checkout and the runtime tree must agree on what platform this is.

`detect_platform()` returns "colab" for anything with a /content mount, checked
before /kaggle. A notebook that tested /kaggle first cloned the checkout to
/kaggle/working/video-dubbing while the runtime tree - uploads, renders, and the
server log the user is told to read - went to /content/videotrans-runtime:

    File "/kaggle/working/video-dubbing/engine/app.py", line 429, in process_video_task
    Server log: /content/videotrans-runtime/logs/server.log

Two volumes for one session. The notebooks used to share one cell list and
decide at run time, which is what made that possible. They are now written
separately - `build_colab.py` and `build_kaggle.py` - with the path baked in as
a literal, so there is no platform question left to answer wrongly. These tests
pin that: each notebook resolves to its own platform's path, mentions no other
platform's path or SDK, and refuses to run on the wrong machine.
"""

from __future__ import annotations

import ast
import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine"))

import deploy_helpers as runtime  # noqa: E402

NOTEBOOKS = {"colab": ROOT / "deploy" / "notebooks" / "colab.ipynb",
             "kaggle": ROOT / "deploy" / "notebooks" / "kaggle.ipynb"}


def notebook_cells(platform: str) -> list[str]:
    notebook = json.loads(NOTEBOOKS[platform].read_text(encoding="utf-8"))
    return ["".join(cell["source"]) for cell in notebook["cells"]]


def code_cells(platform: str) -> list[str]:
    notebook = json.loads(NOTEBOOKS[platform].read_text(encoding="utf-8"))
    return ["".join(cell["source"]) for cell in notebook["cells"]
            if cell["cell_type"] == "code"]


def notebook_source(platform: str) -> str:
    return "\n".join(notebook_cells(platform))


def resolver_source(platform: str) -> str:
    """The `_resolve_repo_dir` function, read out of the notebook itself.

    Read from the notebook rather than the generator: what runs is what is
    tested, so a hand-edited notebook cannot pass on the generator's behalf.
    """
    for cell in notebook_cells(platform):
        try:
            tree = ast.parse(cell)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "_resolve_repo_dir":
                return ast.get_source_segment(cell, node)
    raise AssertionError(f"_resolve_repo_dir not found in {platform}.ipynb")


def resolve(platform: str, existing: set[str], env: dict | None = None,
            cwd: str = "/somewhere") -> str:
    """Run the notebook's own resolver against a described filesystem."""
    with mock.patch("os.path.isfile", lambda p: p in existing), \
            mock.patch("os.getcwd", lambda: cwd), \
            mock.patch.dict(os.environ, dict(env or {}), clear=True):
        namespace: dict = {}
        exec(resolver_source(platform), namespace)      # noqa: S102
        return namespace["_resolve_repo_dir"]()


def guard_source(platform: str) -> str:
    """The platform guard from the first cell, up to and including its raise."""
    for cell in notebook_cells(platform):
        if "This is the " in cell and "raise RuntimeError" in cell:
            start = cell.index("# This notebook is the ")
            end = cell.index('instead.")', start) + len('instead.")')
            return cell[start:end]
    raise AssertionError(f"platform guard not found in {platform}.ipynb")


def run_guard(platform: str, existing: set[str], env: dict | None = None) -> None:
    with mock.patch("os.path.isdir", lambda p: p in existing), \
            mock.patch.dict(os.environ, dict(env or {}), clear=True):
        exec(guard_source(platform), {"os": os})        # noqa: S102


class RepoDirRuleTests(unittest.TestCase):
    def test_repo_and_runtime_tree_share_a_parent(self):
        for platform in ("colab", "kaggle"):
            with self.subTest(platform=platform):
                self.assertEqual(
                    runtime.repo_dir(platform).parent,
                    runtime.default_runtime_root(platform).parent,
                    f"on {platform} the checkout and the runtime tree are on "
                    "different volumes",
                )

    def test_each_notebook_defaults_to_its_own_platform_path(self):
        # The literal, with nothing on disk: no detection, no guessing.
        self.assertEqual(resolve("colab", set()), "/content/video-dubbing")
        self.assertEqual(resolve("kaggle", set()), "/kaggle/working/video-dubbing")

    def test_each_notebook_matches_repo_dir(self):
        for platform in NOTEBOOKS:
            with self.subTest(platform=platform):
                self.assertEqual(resolve(platform, set()),
                                 runtime.repo_dir(platform).as_posix())

    def test_a_kaggle_mount_cannot_move_the_colab_checkout(self):
        # The old failure: a Kaggle image also mounts /content, so a shared
        # notebook had to decide between them. The Colab notebook has no
        # /kaggle branch at all - there is nothing to decide.
        self.assertEqual(resolve("colab", {"/content", "/kaggle"},
                                 {"KAGGLE_KERNEL_RUN_TYPE": "Interactive"}),
                         "/content/video-dubbing")

    def test_a_content_mount_cannot_move_the_kaggle_checkout(self):
        self.assertEqual(resolve("kaggle", {"/content", "/kaggle"},
                                 {"COLAB_GPU": "1"}),
                         "/kaggle/working/video-dubbing")

    def test_an_existing_checkout_is_used_where_it_sits(self):
        # An unzipped copy has no .git and may not be at the platform path.
        self.assertEqual(resolve("kaggle", {"/tmp/here/requirements.txt"},
                                 cwd="/tmp/here"), "/tmp/here")
        self.assertEqual(resolve("colab", {"/tmp/here/requirements.txt"},
                                 cwd="/tmp/here"), "/tmp/here")

    def test_a_pinned_path_wins(self):
        for platform in NOTEBOOKS:
            with self.subTest(platform=platform):
                self.assertEqual(
                    resolve(platform, {"/pinned/requirements.txt"},
                            {"VIDEOTRANS_REPO_DIR": "/pinned"}),
                    "/pinned")


class RuntimeRootTests(unittest.TestCase):
    """The runtime root must be named by the notebook, not detected.

    A Colab VM that also carries a /kaggle directory answered "kaggle", so the
    renders went to /kaggle/working/videotrans-runtime while the checkout was
    under /content - two volumes in one session, and the runtime tree was gone
    when the session ended. The runtime cell pins RUNTIME_DIR instead, and an
    explicit RUNTIME_DIR still wins.
    """

    def test_a_pinned_runtime_dir_beats_a_wrong_platform_answer(self):
        with mock.patch.dict(os.environ,
                             {"RUNTIME_DIR": "/content/videotrans-runtime",
                              "KAGGLE_KERNEL_RUN_TYPE": "Interactive"},
                             clear=True), \
                mock.patch("os.path.isdir",
                           lambda p: p in {"/content", "/kaggle"}):
            self.assertEqual(runtime.detect_platform(), "kaggle")
            self.assertEqual(runtime.default_runtime_root().as_posix(),
                             "/content/videotrans-runtime")


class PlatformGuardTests(unittest.TestCase):
    """Each notebook refuses to run on the other platform, loudly."""

    def test_the_colab_notebook_runs_on_colab(self):
        run_guard("colab", {"/content"})
        run_guard("colab", set(), {"COLAB_GPU": "1"})

    def test_the_colab_notebook_refuses_a_kaggle_machine(self):
        with self.assertRaisesRegex(RuntimeError, "open kaggle.ipynb"):
            run_guard("colab", {"/kaggle"},
                      {"KAGGLE_KERNEL_RUN_TYPE": "Interactive"})

    def test_the_kaggle_notebook_runs_on_kaggle(self):
        run_guard("kaggle", {"/kaggle"})
        run_guard("kaggle", set(), {"KAGGLE_KERNEL_RUN_TYPE": "Interactive"})

    def test_the_kaggle_notebook_refuses_a_colab_machine(self):
        with self.assertRaisesRegex(RuntimeError, "open colab.ipynb"):
            run_guard("kaggle", {"/content"}, {"COLAB_GPU": "1"})

    def test_a_pinned_checkout_skips_the_guard(self):
        # Someone running the notebook against their own machine says so with
        # the pin, and the guard gets out of the way.
        for platform in NOTEBOOKS:
            with self.subTest(platform=platform):
                run_guard(platform, set(), {"VIDEOTRANS_REPO_DIR": "/somewhere"})


class DetectPlatformTests(unittest.TestCase):
    """Kaggle must win over Colab when both markers are present.

    A Kaggle image also mounts /content, so a `/content`-first test called a
    Kaggle session "colab": the runtime tree went to /content/videotrans-runtime
    while the checkout was under /kaggle/working. The environment variables come
    first because they are definitive; the directories are only a fallback.
    """

    def _detect(self, dirs, env):
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("os.path.isdir", lambda p: p in dirs), \
                mock.patch("os.path.exists", lambda p: p == "/.dockerenv"
                           and "/.dockerenv" in dirs):
            return runtime.detect_platform()

    def test_kaggle_env_var_beats_a_content_mount(self):
        self.assertEqual(
            self._detect({"/content", "/kaggle"},
                         {"KAGGLE_KERNEL_RUN_TYPE": "Interactive"}),
            "kaggle")

    def test_kaggle_directory_beats_a_content_mount(self):
        self.assertEqual(self._detect({"/content", "/kaggle"}, {}), "kaggle")

    def test_colab_env_var(self):
        self.assertEqual(self._detect(set(), {"COLAB_GPU": "1"}), "colab")

    def test_colab_directory(self):
        self.assertEqual(self._detect({"/content"}, {}), "colab")

    def test_docker(self):
        self.assertEqual(self._detect({"/.dockerenv"}, {}), "docker")

    def test_local(self):
        self.assertEqual(self._detect(set(), {}), "local")

    def test_agrees_with_repo_dir_for_kaggle_when_both_exist(self):
        # detect_platform and repo_dir must pick the same platform.
        platform = self._detect({"/content", "/kaggle"}, {})
        self.assertEqual(platform, "kaggle")
        self.assertEqual(runtime.repo_dir(platform).as_posix(),
                         "/kaggle/working/video-dubbing")


class GeneratedNotebookTests(unittest.TestCase):
    """The committed notebooks must match their generators' current cells."""

    def test_both_notebooks_use_the_tee_safe_follower(self):
        for platform in NOTEBOOKS:
            with self.subTest(notebook=platform):
                src = notebook_source(platform)
                self.assertIn("runtime.follow_log(", src,
                              "regenerate: python deploy/notebooks/build_colab.py "
                              "and build_kaggle.py")
                self.assertNotIn("fh.readline()", src,
                                 "the old print-a-read-line loop is back")

    def test_both_notebooks_fetch_the_vendored_fork(self):
        for platform in NOTEBOOKS:
            with self.subTest(notebook=platform):
                self.assertIn("scripts/vendor_f5_tts.py",
                              notebook_source(platform),
                              "the Indian-language voice needs the f5_tts fork "
                              "fetched during setup")

    def test_neither_notebook_detects_a_platform(self):
        # The whole point of the split: a notebook that asks which platform it
        # is on can get the answer wrong. A Colab VM that carries a /kaggle
        # directory answered "kaggle" and put the renders on a volume the
        # session does not keep, so nothing here may ask.
        for platform in NOTEBOOKS:
            with self.subTest(notebook=platform):
                src = notebook_source(platform)
                self.assertNotIn("notebook_public_url", src)
                self.assertNotIn("detect_platform", src)

    def test_each_notebook_pins_its_own_runtime_root(self):
        # Named, not detected: the runtime cell states this platform's root as
        # the default for RUNTIME_DIR, so a wrong platform answer cannot move
        # the renders. An explicit RUNTIME_DIR still wins.
        for platform in NOTEBOOKS:
            with self.subTest(notebook=platform):
                expected = runtime.runtime_root(platform).as_posix()
                self.assertIn(
                    f'os.environ.setdefault("RUNTIME_DIR", "{expected}")',
                    notebook_source(platform))

    def test_the_colab_notebook_names_only_colab(self):
        src = notebook_source("colab")
        self.assertIn('"/content/video-dubbing"', src)
        self.assertIn("from google.colab import userdata", src)
        self.assertNotIn("/kaggle/working", src)
        self.assertNotIn("kaggle_secrets", src)

    def test_the_kaggle_notebook_names_only_kaggle(self):
        src = notebook_source("kaggle")
        self.assertIn('"/kaggle/working/video-dubbing"', src)
        self.assertIn("from kaggle_secrets import UserSecretsClient", src)
        self.assertNotIn("/content/video-dubbing", src)
        self.assertNotIn("from google.colab", src)

    def test_both_notebooks_carry_the_repo_dir_round_trip(self):
        # One resolver, decided once, then read by every later cell - including
        # the server subprocess - so no cell can recompute a different path.
        for platform in NOTEBOOKS:
            with self.subTest(notebook=platform):
                src = notebook_source(platform)
                self.assertIn("def _resolve_repo_dir():", src)
                self.assertIn('os.environ["VIDEOTRANS_REPO_DIR"] = REPO_DIR', src)
                self.assertIn('os.environ.get("VIDEOTRANS_REPO_DIR")', src)

    def test_the_secret_cell_uses_this_platforms_sdk(self):
        # A secret added after the kernel started is not in os.environ; the
        # token cell has to fetch it through the platform SDK and export it,
        # or the download step never sees it.
        self.assertIn('userdata.get("HF_TOKEN")', notebook_source("colab"))
        self.assertIn('get_secret("HF_TOKEN")', notebook_source("kaggle"))

    def test_notebooks_have_cell_ids(self):
        # nbformat 4.5 requires an id per cell; hand-edited cells lose them.
        for platform in NOTEBOOKS:
            with self.subTest(notebook=platform):
                notebook = json.loads(NOTEBOOKS[platform].read_text(encoding="utf-8"))
                self.assertTrue(all("id" in cell for cell in notebook["cells"]))

    def test_every_code_cell_is_valid_python(self):
        # The notebooks are generated by string interpolation, so a stray brace
        # or an unfilled placeholder is a syntax error in someone's session.
        for platform in NOTEBOOKS:
            for index, cell in enumerate(code_cells(platform)):
                with self.subTest(notebook=platform, cell=index):
                    if cell.lstrip().startswith(("%", "!")):
                        continue
                    ast.parse(cell)


if __name__ == "__main__":
    unittest.main()
