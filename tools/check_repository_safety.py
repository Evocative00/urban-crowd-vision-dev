from __future__ import annotations
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_PARTS = {'.venv', '__pycache__', '.pytest_cache', 'backups'}
FORBIDDEN_SUFFIXES = {'.pt', '.onnx', '.engine', '.zip', '.7z', '.rar', '.env'}
SENSITIVE_PREFIXES = [ROOT/'data'/'raw_videos', ROOT/'data'/'v2_2_eval', ROOT/'data'/'sites', ROOT/'outputs']
MAX_BYTES = 25 * 1024 * 1024

problems = []
for p in ROOT.rglob('*'):
    if not p.is_file() or '.git' in p.parts:
        continue
    rel = p.relative_to(ROOT)
    if any(part in FORBIDDEN_PARTS for part in rel.parts):
        problems.append((rel, 'forbidden directory'))
    if p.suffix.lower() in FORBIDDEN_SUFFIXES:
        problems.append((rel, f'forbidden suffix {p.suffix}'))
    if p.stat().st_size > MAX_BYTES:
        problems.append((rel, f'file larger than 25MB ({p.stat().st_size/1024/1024:.1f}MB)'))
    for base in SENSITIVE_PREFIXES:
        try:
            sub = p.relative_to(base)
        except ValueError:
            continue
        if p.name != '.gitkeep':
            problems.append((rel, f'sensitive/generated path under {base.relative_to(ROOT)}'))

# simple secret name scan
for name in ['service_account.json', 'credentials.json', '.env']:
    for p in ROOT.rglob(name):
        if p.is_file(): problems.append((p.relative_to(ROOT), 'credential-like filename'))

if problems:
    print('[FAIL] Repository safety check found files that should not be committed:')
    seen=set()
    for rel, reason in problems:
        key=(str(rel),reason)
        if key in seen: continue
        seen.add(key)
        print(f' - {rel}: {reason}')
    sys.exit(1)

print('[PASS] No model weights, raw videos, annotations, outputs, archives, secrets, or files over 25MB were found.')
