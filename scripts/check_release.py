"""Check tracked documentation paths and common credential formats without printing matches."""

import re
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from urllib.parse import unquote, urlsplit

SECRET = re.compile(
    rb"sk-(?:proj-|ant-)?[A-Za-z0-9_-]{32,}|gh[pousr]_[A-Za-z0-9]{32,}|github_pat_\w{30,}|AIza[\w-]{35}"
)


def check_credentials(path: Path, content: bytes) -> None:
    settings = path.name.startswith(".env") and path.name != ".env.example"
    if settings or path.suffix in {".key", ".pem"} or SECRET.search(content):
        raise SystemExit(f"Review possible credential in {path}")


files = subprocess.check_output(["git", "ls-files", "-z"]).decode().split("\0")
for name in filter(None, files):
    path = Path(name)
    check_credentials(path, path.read_bytes())
    if path.suffix == ".md":
        for target in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            link = urlsplit(target)
            if not link.scheme and link.path and not (path.parent / unquote(link.path)).exists():
                raise SystemExit(f"Missing local link in {path}")

# Inspect the actual distributions as well as the checkout before uploading.
for archive in sys.argv[1:]:
    if archive.endswith(".whl"):
        with zipfile.ZipFile(archive) as wheel:
            for entry in wheel.infolist():
                check_credentials(Path(entry.filename), wheel.read(entry))
    elif archive.endswith(".tar.gz"):
        with tarfile.open(archive) as source:
            for member in source:
                if member.isfile():
                    stream = source.extractfile(member)
                    assert stream is not None
                    check_credentials(Path(member.name), stream.read())
    else:
        raise SystemExit(f"Unexpected distribution format: {archive}")
    print(f"Credential scan passed for {Path(archive).name}")
