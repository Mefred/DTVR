"""Fetch only manifest entries at immutable revisions, outside the checkout."""
import hashlib
import subprocess
from common import HERE, MODELS

for line in (HERE / "models.tsv").read_text().splitlines():
    repo, revision, *names = line.split()
    for name in names:
        dest = MODELS / repo / name
        if not dest.exists():
            dest.parent.mkdir(exist_ok=True, parents=True)
            temp = dest.with_suffix(dest.suffix + ".part")
            subprocess.run(["curl", "--fail", "--location", "--retry", "3",
                            f"https://huggingface.co/{repo}/resolve/{revision}/{name}",
                            "-o", temp], check=True)
            temp.rename(dest)
        with dest.open("rb") as stream:
            print(hashlib.file_digest(stream, "sha256").hexdigest(), " ", repo + "/" + name, sep="")
