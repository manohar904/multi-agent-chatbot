"""Web chat users. When at least one exists, the web chat asks for a name and password.

Manage them from the project folder:
    uv run python -m app.users add <name>      (asks for the password)
    uv run python -m app.users remove <name>
    uv run python -m app.users list
"""

import base64
import getpass
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import sys
import time
from pathlib import Path
from threading import Lock

from app.config import get_settings
from app.user_facts import get_fact_store

NAME_PATTERN = re.compile(r"[a-z0-9_.-]{1,32}")
MIN_PASSWORD_CHARS = 10
MAX_FAILURES = 5  # wrong passwords in a row before a name is locked
LOCK_SECONDS = 300
OWNER_SEPARATOR = ":"  # conversation IDs start with their owner's name and this

# scrypt settings: about 16 MB of memory and a tenth of a second per check.
_SCRYPT = {"n": 2**14, "r": 8, "p": 1}


class UserError(ValueError):
    """A name or password can't be used. The message is safe to show."""


class UserStore:
    """Names and password hashes, kept in a JSON file. Passwords themselves are never stored."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._failures: dict[str, tuple[int, float]] = {}  # name -> (wrong passwords, time of the last)
        self._lock = Lock()

    def names(self) -> list[str]:
        return sorted(self._load())

    def add(self, name: str, password: str) -> None:
        """Add a user, or change the password of an existing one."""
        if not NAME_PATTERN.fullmatch(name):
            raise UserError("Use 1 to 32 lower-case letters, digits, dots, dashes or underscores for the name.")
        if len(password) < MIN_PASSWORD_CHARS:
            raise UserError(f"The password needs at least {MIN_PASSWORD_CHARS} characters.")
        users = self._load()
        users[name] = _hash(password)
        self._save(users)

    def remove(self, name: str) -> None:
        users = self._load()
        if users.pop(name, None) is None:
            raise UserError(f"There is no user {name}.")
        self._save(users)

    def check(self, name: str, password: str) -> bool:
        """Return whether the password is right. Raises UserError while the name is locked."""
        with self._lock:
            count, last = self._failures.get(name, (0, 0.0))
            wait = last + LOCK_SECONDS - time.monotonic()
            if count >= MAX_FAILURES and wait > 0:
                raise UserError(f"Too many wrong passwords. Try again in {math.ceil(wait / 60)} minutes.")
        stored = self._load().get(name)
        # An unknown name takes as long as a wrong password, so names can't be guessed by timing.
        right = _matches(password, stored or _DUMMY_HASH) and stored is not None
        with self._lock:
            if right:
                self._failures.pop(name, None)
            else:
                count, _ = self._failures.get(name, (0, 0.0))
                self._failures[name] = (0 if count >= MAX_FAILURES else count) + 1, time.monotonic()
        return right

    def _load(self) -> dict[str, str]:
        try:
            return json.loads(self._path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}

    def _save(self, users: dict[str, str]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._path.with_name(self._path.name + ".tmp")
        temporary.write_text(json.dumps(users, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(temporary, self._path)  # never leaves a half-written file


def owns(user: str, thread_id: str) -> bool:
    """Return whether a conversation belongs to this user."""
    return thread_id.startswith(user + OWNER_SEPARATOR)


def _hash(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, **_SCRYPT)
    encode = base64.b64encode
    return f"scrypt${_SCRYPT['n']}${_SCRYPT['r']}${_SCRYPT['p']}${encode(salt).decode()}${encode(digest).decode()}"


def _matches(password: str, stored: str) -> bool:
    try:
        _, n, r, p, salt, digest = stored.split("$")
        expected = base64.b64decode(digest)
        actual = hashlib.scrypt(
            password.encode(), salt=base64.b64decode(salt), n=int(n), r=int(r), p=int(p), dklen=len(expected)
        )
    except ValueError:
        return False
    return hmac.compare_digest(actual, expected)


_DUMMY_HASH = _hash(secrets.token_urlsafe())


def main(args: list[str]) -> int:
    """Run the command line for managing users."""
    store = UserStore(get_settings().users_path)
    command, *rest = args or ["help"]
    try:
        if command == "list" and not rest:
            print("\n".join(store.names()) or "No users. The web chat doesn't ask for a login.")
        elif command == "add" and len(rest) == 1:
            password = getpass.getpass(f"Password for {rest[0]}: ")
            if password != getpass.getpass("Again: "):
                raise UserError("The passwords are different.")
            store.add(rest[0], password)
            print(f"Saved {rest[0]}. The web chat now asks for a login.")
        elif command == "remove" and len(rest) == 1:
            store.remove(rest[0])
            if facts := get_fact_store():  # a new user with the same name mustn't see them
                facts.remove_all(rest[0].strip().lower())
            print(f"Removed {rest[0]} and the facts remembered about them. Their conversations stay on this computer.")
        else:
            print(__doc__)
            return 2
    except UserError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
