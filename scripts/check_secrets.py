"""Pre-commit hook: block commits that contain API keys or private keys.

Add `# pragma: allowlist secret` to a line to allow an intentional fake value (e.g. in tests).
Usage (pre-commit passes file names): python scripts/check_secrets.py FILE [FILE ...]
"""

import re
import sys
from pathlib import Path

PATTERNS = {
    "Langfuse key": re.compile(r"\b[ps]k-lf-[0-9a-f]{8}-[0-9a-f]{4}"),
    "Groq key": re.compile(r"\bgsk_[A-Za-z0-9]{20,}"),
    "Google API key": re.compile(r"\bAIza[0-9A-Za-z_-]{30,}"),
    "Google AQ key": re.compile(r"\bAQ\.[A-Za-z0-9_-]{30,}"),
    "OpenAI-style key": re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{32,}"),
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |)PRIVATE KEY-----"),
}
ALLOW = "pragma: allowlist secret"


def scan(path: Path) -> list[str]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (UnicodeDecodeError, OSError):
        return []  # binary or unreadable
    return [
        f"{path}:{n}: possible {name}"
        for n, line in enumerate(lines, 1)
        if ALLOW not in line
        for name, pattern in PATTERNS.items()
        if pattern.search(line)
    ]


def main(argv: list[str]) -> int:
    findings = [f for arg in argv for f in scan(Path(arg))]
    for f in findings:
        print(f)
    if findings:
        print("\nSecrets found. Move them to .env (git-ignored) or mark fakes with '# pragma: allowlist secret'.")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
