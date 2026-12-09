import hashlib

MAX_FILE_SIZE = 10 * 1024 * 1024

ALLOWED_EXTENSIONS = (".pdf", ".txt")


def validate_file(filename, file_size):
    if not filename.lower().endswith(ALLOWED_EXTENSIONS):
        return "Only PDF and TXT files are allowed."

    if file_size <= 0:
        return "Empty file is not allowed."

    if file_size > MAX_FILE_SIZE:
        return "File exceeds the 10 MB limit."

    return None


def calculate_fingerprint(file_bytes):
    return hashlib.sha256(file_bytes).hexdigest()
