import hashlib
from pathlib import Path


def calculate_sha256(file_path: Path) -> str:
    """Calculate SHA256 hash of a file."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def get_files_recursively(dir_path: Path, skip_hidden: bool = True) -> list[Path]:
    """Get all files in directory recursively."""
    files = []
    if not dir_path.exists() or not dir_path.is_dir():
        return files

    for item in dir_path.iterdir():
        # Skip hidden files/directories
        if skip_hidden and item.name.startswith("."):
            continue

        if item.is_file():
            files.append(item)
        elif item.is_dir():
            files.extend(get_files_recursively(item, skip_hidden))

    return files


def get_relative_path(file_path: Path, base_path: Path) -> str:
    """Get relative path from base path."""
    return str(file_path.relative_to(base_path))
