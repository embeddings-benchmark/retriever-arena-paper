"""The layout of the study's tables in the paper. The scripts that fill them in start from a copy of templates/."""
import shutil
from pathlib import Path


def start_from_templates(paper):
    """Copy the templates that the folder does not have yet."""
    source = Path(__file__).resolve().parent / "templates"
    (Path(paper) / "figures").mkdir(parents=True, exist_ok=True)
    for file in source.rglob("*.tex"):
        target = Path(paper) / file.relative_to(source)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(file, target)
