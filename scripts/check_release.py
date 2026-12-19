"""Check tracked documentation paths and common credential formats without printing matches."""

import re
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit

SECRET = re.compile(
    rb"sk-(?:proj-|ant-)?[A-Za-z0-9_-]{32,}|gh[pousr]_[A-Za-z0-9]{32,}|github_pat_\w{30,}|AIza[\w-]{35}"
)
files = subprocess.check_output(["git", "ls-files", "-z"]).decode().split("\0")
for name in filter(None, files):
    path = Path(name)
    if path.name == ".env" or path.suffix in {".key", ".pem"} or SECRET.search(path.read_bytes()):
        raise SystemExit(f"Review possible credential in {path}")
    if path.suffix == ".md":
        for target in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            link = urlsplit(target)
            if not link.scheme and link.path and not (path.parent / unquote(link.path)).exists():
                raise SystemExit(f"Missing local link in {path}")
