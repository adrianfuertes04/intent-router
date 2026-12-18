import hashlib
from pathlib import Path
from urllib.request import urlopen


def fetch(name, url, expected):
    path = Path("data") / name
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        payload = path.read_bytes()
    else:
        with urlopen(url, timeout=60) as response:
            payload = response.read()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 for {name}")
    if not path.exists():
        path.write_bytes(payload)
    return path
