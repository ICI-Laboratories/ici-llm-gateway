"""Provision per-app gateway credentials as root, without printing or rotating keys."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import pwd
import secrets
import tempfile

APPS = (
    'admin', 'sara', 'skilldex', 'alumni', 'examgen', 'slidercreator',
    'smartdoc', 'enterprisechat', 'guardai', 'agentagenda', 'sarapad',
    'fimebot', 'bitacora', 'deepseek-harness',
)
KEYFILE = Path('/etc/ailauncher/app-keys.json')
CLIENTS = Path('/home/cite/local-ai/clients')


def write_private(path, content, uid, gid, mode):
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as tmp:
        try:
            tmp.write(content)
            tmp.flush()
            os.fchown(tmp.fileno(), uid, gid)
            os.fchmod(tmp.fileno(), mode)
            os.fsync(tmp.fileno())
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def provision(apps):
    owner = pwd.getpwnam('cite')
    KEYFILE.parent.mkdir(mode=0o750, exist_ok=True)
    # Lock the directory, whose inode is stable across atomic keyfile replacements.
    lock = os.open(KEYFILE.parent, os.O_DIRECTORY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        keys = json.loads(KEYFILE.read_text()) if KEYFILE.exists() else {}
        missing = [app for app in apps if app not in keys]
        if missing:
            keys.update({app: secrets.token_urlsafe(36) for app in missing})
            write_private(KEYFILE, json.dumps(keys), 10001, 10001, 0o400)
            os.fsync(lock)
        else:
            # Restore registry ownership and permissions without changing the mounted inode.
            os.chown(KEYFILE, 10001, 10001)
            KEYFILE.chmod(0o400)

        CLIENTS.mkdir(mode=0o700, exist_ok=True)
        os.chown(CLIENTS, owner.pw_uid, owner.pw_gid)
        for app in apps:
            content = (
                'LLM_GATEWAY_BASE_URL=http://llm-gateway:8000/v1\n'
                'LLM_GATEWAY_API_KEY=' + keys[app] + '\n'
                '# SDK compatibility: these aliases point to the same gateway.\n'
                'OPENAI_BASE_URL=http://llm-gateway:8000/v1\n'
                'OPENAI_MODEL=qwen-local\n'
                'OPENAI_API_KEY=' + keys[app] + '\n'
            )
            write_private(CLIENTS / (app + '.env'), content, owner.pw_uid, owner.pw_gid, 0o600)
    finally:
        os.close(lock)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--app', choices=APPS, help='Provision only this application.')
    args = parser.parse_args()
    provision((args.app,) if args.app else APPS)
