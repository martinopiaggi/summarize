"""Collision-safe files for finished summaries."""

import hashlib
import re
from datetime import datetime
from pathlib import Path
from typing import Union


def save_output(output_dir: Union[str, Path], source: str, content: Union[str, bytes], extension: str) -> Path:
    """Write ``content`` to a new file named after ``source``; never overwrites one.

    ``extension`` includes the dot. The name ends in ``_<date>_<time>`` and carries
    a short hash of the whole source, because many URLs share a last path segment
    (every YouTube link is ``watch``). A counter separates runs in the same second.
    """
    data = content.encode("utf-8") if isinstance(content, str) else content
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)

    name = re.split(r"[\\/]", re.split(r"[?#]", source)[0])[-1]
    slug = re.sub(r"[^\w.-]+", "_", name).strip("._")[:50] or "summary"
    source_id = hashlib.sha256(source.encode("utf-8", "surrogatepass")).hexdigest()[:8]
    stem = f"{slug}_{source_id}"
    timestamp = f"{datetime.now():%Y%m%d_%H%M%S}"

    attempt = 1
    while True:
        counter = f"-{attempt}" if attempt > 1 else ""
        path = directory / f"{stem}{counter}_{timestamp}{extension}"
        try:
            file = path.open("xb")
        except FileExistsError:
            attempt += 1
            continue
        try:
            with file:
                file.write(data)
        except OSError:
            path.unlink(missing_ok=True)  # do not leave a truncated summary behind
            raise
        return path
