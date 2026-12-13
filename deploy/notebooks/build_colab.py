#!/usr/bin/env python3
"""
Write `colab.ipynb`.

Everything Colab-specific lives here: the checkout path, the secret API, the
kernel-proxy URL, the menu paths. `notebook_cells` holds the shared text and
interpolates these values, so the notebook this produces contains no platform
detection - it already knows where it is.

    python deploy/notebooks/build_colab.py

The generated notebook is committed, so a user never runs this.
"""

from __future__ import annotations

import os

import notebook_cells as nc

COLAB = nc.Platform(
    name="Colab",
    slug="colab",
    guard='# This notebook is the Colab one: every path below is Colab\'s. Running it\n# somewhere else would install into a directory that platform does not mount,\n# so refuse instead of guessing. Pin VIDEOTRANS_REPO_DIR to run it elsewhere.\nif not os.environ.get("VIDEOTRANS_REPO_DIR") and not (\n        os.environ.get("COLAB_GPU") or os.path.isdir("/content")):\n    raise RuntimeError(\n        "This is the Colab notebook. On Kaggle, open kaggle.ipynb instead.")',
    repo_dir="/content/video-dubbing",
    runtime_dir="/content/videotrans-runtime",
    secret_snippet='        from google.colab import userdata\n'
                   '        os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")',
    gpu_line="In Colab: **Runtime -> Change runtime type -> T4 GPU**.",
    restart_menu="Runtime -> Restart session",
    # The kernel proxy is Colab's own route to the browser, so ask it first and
    # only fall back to the loopback address (which the tunnel cell can lift).
    url_expr='runtime.colab_proxy_url(PORT) or runtime.public_url(PORT, "0.0.0.0")',
    url_note="Run the next cell (Open a public URL) to open a tunnel.",
    tunnel_note="""
Colab can proxy the port itself, so the server cell usually prints a working
`https://...` URL and this cell just confirms it.

If the proxy did not answer - it returns nothing when the frontend is busy -
this cell opens a Cloudflare quick tunnel instead: no account, no token, a
throwaway `https://...trycloudflare.com` URL. Copy it and open it with `/app/`
on the end. It is valid only while this notebook is running.
""",
    tunnel_body='''
import os

# Colab's kernel proxy, retried by the helper. A loopback answer means the
# frontend was busy, not that the app is down, so fall through to a tunnel.
current = runtime.colab_proxy_url(PORT) or runtime.public_url(PORT, "0.0.0.0")

if not current.startswith(("http://127.0.0.1", "http://localhost")):
    print("Already reachable from your browser at:")
    print("  " + current + "/app/")
else:
    print("The kernel proxy did not answer; opening a Cloudflare quick tunnel...")
    public = runtime.cloudflared_public_url(PORT)
    if public:
        print()
        print("=" * 62)
        print("  Public URL: " + public + "/app/")
        print("=" * 62)
        print("Open that in your browser. It is valid only while this")
        print("notebook is running.")
    else:
        print()
        print("The tunnel did not come up. The app is reachable only from")
        print("inside this VM at " + current + "/app/.")
        print("Re-run this cell once the notebook has settled.")
''',
)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    nc.write(os.path.join(here, "colab.ipynb"), nc.cells(COLAB))
