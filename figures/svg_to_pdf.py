"""Write figure1.pdf, judging.pdf and icon.pdf from the SVG files beside this script, which are drawn by hand.

Needs rsvg-convert (`apt install librsvg2-bin` or `conda install -c conda-forge librsvg`). The font is the copy of
Liberation Sans in analysis/fonts."""
import os
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as cache:
    config = Path(cache) / "fonts.conf"
    config.write_text(f"""<?xml version="1.0"?><!DOCTYPE fontconfig SYSTEM "fonts.dtd">
<fontconfig><dir>{HERE.parent / "analysis" / "fonts"}</dir><cachedir>{cache}</cachedir></fontconfig>""")
    for name in ("figure1", "judging", "icon"):
        subprocess.run(["rsvg-convert", "-f", "pdf", "-o", HERE / f"{name}.pdf", HERE / f"{name}.svg"], check=True,
                       env={**os.environ, "FONTCONFIG_FILE": str(config)})
