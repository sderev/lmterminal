"""Read application data at explicit paths; only writes create files."""

import json
import os
import stat
import tempfile
from pathlib import Path


class StorageError(ValueError):
    """Stored application data cannot be used."""


def load_config(config_path: Path) -> dict:
    """
    Read configuration without changing it; invalid contents raise StorageError.
    """
    try:
        with open(config_path, "r", encoding="UTF-8") as file:
            config = json.load(file)
    except (json.JSONDecodeError, UnicodeError):
        raise StorageError("config.json must contain valid UTF-8 JSON.") from None
    except OSError:
        return {}

    if not isinstance(config, dict):
        raise StorageError("config.json must contain a JSON object.")

    return config


def read_api_key(key_file_path: Path, provider: str = "openai") -> str:
    """Return a stored key, falling back to the provider's environment variable."""
    stored = read_stored_api_key(key_file_path, provider)
    return stored or os.environ.get(f"{provider.upper()}_API_KEY", "").strip()


def read_stored_api_key(key_file_path: Path, provider: str = "openai") -> str:
    """Return only the stored key for key management."""
    return _read_keys(key_file_path).get(provider, "").strip()


def _read_keys(key_file_path: Path) -> dict[str, str]:
    """Read the provider-key mapping without exposing invalid contents in errors."""
    try:
        with open(key_file_path, "r", encoding="UTF-8") as key_file:
            keys = json.load(key_file)
    except FileNotFoundError:
        return {}
    except (json.JSONDecodeError, UnicodeError):
        raise StorageError("keys.json must contain valid UTF-8 JSON.") from None
    except OSError:
        raise StorageError("Cannot read keys.json.") from None
    if not isinstance(keys, dict) or any(not isinstance(value, str) for value in keys.values()):
        raise StorageError("keys.json must contain an object with string key values.")
    return keys


def write_key(key_file_path: Path, key: str, provider: str = "openai") -> None:
    """Replace one provider's stored key while preserving the other entries."""
    import fcntl

    if not isinstance(key, str):
        raise StorageError("API key must be a string.")
    key_file_path.parent.mkdir(parents=True, exist_ok=True)
    target = key_file_path.resolve()
    lock_path = target.with_name(f".{target.name}.lock")
    lock = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        lock_mode = os.fstat(lock).st_mode
        if not stat.S_ISREG(lock_mode):
            raise StorageError("The key lock must be a regular file.")
        if stat.S_IMODE(lock_mode) != 0o600:
            os.fchmod(lock, 0o600)
        # Keep the lock in place so writers always share an inode across replacements.
        fcntl.flock(lock, fcntl.LOCK_EX)
        keys = _read_keys(target)
        # Replacement checks directory permissions, so check the existing file separately.
        try:
            existing = os.open(target, os.O_WRONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            pass
        else:
            os.close(existing)
        keys[provider] = key
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="UTF-8", dir=target.parent, delete=False
        ) as key_file:
            candidate = Path(key_file.name)
            try:
                os.fchmod(key_file.fileno(), 0o600)
                json.dump(keys, key_file, indent=4)
                key_file.write("\n")
                key_file.close()
                candidate.replace(target)
            finally:
                candidate.unlink(missing_ok=True)
    finally:
        os.close(lock)
