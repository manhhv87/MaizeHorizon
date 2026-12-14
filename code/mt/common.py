"""Small shared helpers: file hashing and CSV reading."""

import csv
import hashlib


def sha256_file(path, chunk=1 << 22):
    """SHA-256 of a file.

    Args:
        path: Path of the file.
        chunk: Bytes read at a time.

    Returns:
        Hexadecimal digest.
    """
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def read_csv(path):
    """Rows of a CSV file.

    Args:
        path: Path of the file.

    Returns:
        List of dicts, one per row, keyed by the header.
    """
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))
