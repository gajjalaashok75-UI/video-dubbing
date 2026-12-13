#!/usr/bin/env python3
"""
Write `kaggle.ipynb`.

Everything Kaggle-specific lives here: the checkout path, the secrets API, the
tunnel that replaces the port proxy Kaggle does not have, the menu paths.
`notebook_cells` holds the shared text and interpolates these values, so the
notebook this produces contains no platform detection - it already knows where
it is.

    python deploy/notebooks/build_kaggle.py

The generated notebook is committed, so a user never runs this.
"""

from __future__ import annotations

import os

import notebook_cells as nc

KAGGLE = nc.Platform(
    name="Kaggle",
    slug="kaggle",
    guard='# This notebook is the Kaggle one: every path below is Kaggle\'s. A Kaggle\n# image also mounts /content, which is exactly how a shared notebook used to\n# send the checkout to one volume and the runtime tree to another, so refuse\n# instead of guessing. Pin VIDEOTRANS_REPO_DIR to run it elsewhere.\nif not os.environ.get("VIDEOTRANS_REPO_DIR") and not (\n        os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.path.isdir("/kaggle")):\n    raise RuntimeError(\n        "This is the Kaggle notebook. On Colab, open colab.ipynb instead.")',
    repo_dir="/kaggle/working/video-dubbing",
    runtime_dir="/kaggle/working/videotrans-runtime",
    secret_snippet='        from kaggle_secrets import UserSecretsClient\n'
                   '        os.environ["HF_TOKEN"] = ('
                   'UserSecretsClient().get_secret("HF_TOKEN"))',
    gpu_line="In Kaggle: **Settings -> Accelerator -> GPU T4 x2**, and turn "
             "**Internet** on.",
    restart_menu="Run -> Restart session",
    # Kaggle has no port proxy, so the loopback address is all there is until
    # the tunnel cell runs. Nothing is asked of a proxy that does not exist.
    url_expr='runtime.public_url(PORT, "0.0.0.0")',
    url_note="Run the next cell (Open a public URL) to open a tunnel.",
    tunnel_note="""
Kaggle has no port proxy, so the address the server cell prints is inside the
VM and your browser cannot open it.

This cell opens a Cloudflare quick tunnel instead - no account, no token - and
prints a throwaway `https://...trycloudflare.com` URL. Copy it and open it with
`/app/` on the end. It is valid only while this notebook is running.
""",
    tunnel_body='''
import os

# No proxy to ask: Kaggle's only route to the browser is a tunnel.
current = runtime.public_url(PORT, "0.0.0.0")
print("Opening a Cloudflare quick tunnel (no account needed)...")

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
    nc.write(os.path.join(here, "kaggle.ipynb"), nc.cells(KAGGLE))
