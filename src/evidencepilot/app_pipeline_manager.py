"""Keep only one local-Qdrant-backed app pipeline open at a time."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .library_retrieval import library_index_signature
from .pipeline import EvidencePilotPipeline
from .library_pipeline import LibraryEvidencePilotPipeline


class AppPipelineManager:
    """Switch between baseline and uploaded-library pipelines without opening
    two local Qdrant clients against the same storage directory simultaneously.
    """

    def __init__(self, project_root: str | Path):
        self.project_root = Path(project_root).expanduser().resolve()
        self._pipeline: Any | None = None
        self._key: tuple[str, str, str] | None = None

    def get_pipeline(self, mode: str, device: str = "auto"):
        if mode not in {"baseline", "library"}:
            raise ValueError("mode must be 'baseline' or 'library'.")
        signature = library_index_signature(self.project_root) if mode == "library" else "baseline"
        key = (mode, device, signature)
        if self._pipeline is not None and self._key == key:
            return self._pipeline
        self.close()
        if mode == "baseline":
            self._pipeline = EvidencePilotPipeline(project_root=self.project_root, device=device)
        else:
            self._pipeline = LibraryEvidencePilotPipeline(
                project_root=self.project_root,
                workspace_id="local_default",
                device=device,
            )
        self._key = key
        return self._pipeline

    def close(self) -> None:
        if self._pipeline is not None:
            try:
                self._pipeline.close()
            finally:
                self._pipeline = None
                self._key = None
