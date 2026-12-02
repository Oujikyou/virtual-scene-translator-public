"""Audit an explicit source allowlist or the actual Git index, without echoing secrets."""
import argparse
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DIRECTORIES = {'docs', 'tests', 'web', 'third_party', 'tools', 'team_training'}
ROOT_NAMES = {'.gitignore', 'README.md', 'THIRD_PARTY_NOTICES.md', 'requirements.txt', 'requirements-dev.txt', 'requirements-training.txt', 'start.cmd'}
ALLOWED_SUFFIXES = {'.py', '.js', '.html', '.css', '.md', '.txt', '.json', '.cmd', '.apache', '.bsd'}
PUBLIC_TEAM_FILES = frozenset({
    'team_training/README.md',
    'team_training/examples/README.md',
    'team_training/examples/create_synthetic_example.py',
    'team_training/examples/synthetic_composition.sample.json',
    'team_training/examples/synthetic_platform.sample.json',
    'team_training/examples/training_summary.example.json',
})
SECRET = re.compile(r'\b(?:sk-(?:proj-)?[A-Za-z0-9_-]{24,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b')


def allowed(name):
    path = Path(name)
    if '__pycache__' in path.parts:
        return False
    if len(path.parts) == 1:
        return name in ROOT_NAMES or path.suffix in {'.py', '.html', '.css'}
    if path.parts[0] not in DIRECTORIES:
        return False
    if path.parts[0] == 'team_training':
        return path.as_posix() in PUBLIC_TEAM_FILES
    if path.parts[0] == 'third_party':
        return path.suffix.lower() in ALLOWED_SUFFIXES or path.name in {'LICENSE', 'COPYING', 'NOTICE'}
    return path.suffix.lower() in ALLOWED_SUFFIXES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', action='store_true')
    parser.add_argument('--deny-term', action='append', default=[])
    args = parser.parse_args()
    if args.index:
        names = subprocess.check_output(['git', 'ls-files', '--cached', '-z'], cwd=ROOT).decode().split('\0')
        names = [name for name in names if name]
    else:
        names = [p.relative_to(ROOT).as_posix() for p in ROOT.iterdir() if p.is_file() and allowed(p.name)]
        for folder in DIRECTORIES:
            if (ROOT / folder).is_dir():
                names += [p.relative_to(ROOT).as_posix() for p in (ROOT / folder).rglob('*') if p.is_file() and allowed(p.relative_to(ROOT).as_posix())]
    problems = []
    total = 0
    for name in sorted(names):
        if not allowed(name):
            problems.append((name, 'outside source allowlist')); continue
        raw = subprocess.check_output(['git', 'show', ':' + name], cwd=ROOT) if args.index else (ROOT / name).read_bytes()
        total += len(raw)
        if len(raw) > 2 * 1024 * 1024 or b'\x00' in raw:
            problems.append((name, 'binary or oversized file')); continue
        try:
            content = raw.decode('utf-8-sig')
        except UnicodeDecodeError:
            problems.append((name, 'non-text source')); continue
        if SECRET.search(content):
            problems.append((name, 'possible credential'))
        if any(term.casefold() in content.casefold() for term in args.deny_term):
            problems.append((name, 'private identifier'))
    for name, reason in problems:
        print(name + ': ' + reason)
    print(f'audited {len(names)} files / {total} bytes; issues={len(problems)}')
    return bool(problems)


if __name__ == '__main__':
    sys.exit(main())
