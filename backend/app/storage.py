from pathlib import Path


class LocalStorageService:
    def __init__(self):
        self.base_dir = Path("local_storage/skin-scans")
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def upload_bytes(self, object_name: str, data: bytes) -> str:
        file_path = self.base_dir / object_name
        file_path.write_bytes(data)
        return f"http://127.0.0.1:8000/files/{object_name}"
