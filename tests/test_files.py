import hashlib

from src.common.files import atomic_write_text, sha256_file


def test_atomic_write_replaces_content_and_leaves_no_temporary(tmp_path):
    target = tmp_path / "nested" / "file.txt"
    atomic_write_text(target, "old\n")
    atomic_write_text(target, "new\n")
    assert target.read_bytes() == b"new\n"
    assert list(target.parent.iterdir()) == [target]


def test_sha256_file_matches_hashlib(tmp_path):
    target = tmp_path / "blob"
    target.write_bytes(b"abc")
    assert sha256_file(target) == hashlib.sha256(b"abc").hexdigest()
