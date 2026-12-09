import pytest
from upload_security import (
    validate_file,
    calculate_fingerprint,
    MAX_FILE_SIZE
)


def test_pdf_file_allowed():
    assert validate_file("lecture.pdf", 1000) is None


def test_txt_file_allowed():
    assert validate_file("notes.txt", 1000) is None


def test_uppercase_extension_allowed():
    assert validate_file("LECTURE.PDF", 1000) is None


def test_unsupported_extension_rejected():
    result = validate_file("malware.exe", 1000)
    assert result is not None


def test_empty_file_rejected():
    result = validate_file("empty.pdf", 0)
    assert result is not None


def test_file_above_10mb_rejected():
    result = validate_file("large.pdf", MAX_FILE_SIZE + 1)
    assert result is not None


def test_exact_10mb_file_allowed():
    assert validate_file("large.pdf", MAX_FILE_SIZE) is None


def test_same_content_same_fingerprint():
    file1 = calculate_fingerprint(b"Hello Chatbot")
    file2 = calculate_fingerprint(b"Hello Chatbot")
    assert file1 == file2


def test_different_content_different_fingerprint():
    file1 = calculate_fingerprint(b"Hello")
    file2 = calculate_fingerprint(b"World")
    assert file1 != file2
