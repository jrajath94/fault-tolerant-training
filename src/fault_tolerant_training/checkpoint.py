"""Elastic checkpoint/recovery for distributed training.

Provides async-safe checkpoint management with atomic writes, automatic
retention policies, and recovery from node failures. Designed for
distributed training loops where checkpoints must be consistent across
workers and recoverable after partial failures.

Note: Uses pickle for serialization because ML training state (numpy arrays,
optimizer states, RNG state) cannot be represented in JSON. Checkpoints
are only loaded from trusted local filesystem paths.
"""

import hashlib
import json
import logging
import pickle  # nosec B403 - trusted local checkpoint files only
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Default number of checkpoints to retain
DEFAULT_MAX_CHECKPOINTS = 5

# Checkpoint file naming
CHECKPOINT_PREFIX = "checkpoint"
CHECKPOINT_EXTENSION = ".pkl"
METADATA_EXTENSION = ".meta.json"
TEMP_SUFFIX = ".tmp"

# Minimum valid checkpoint size (header + some data)
MIN_CHECKPOINT_BYTES = 64


@dataclass(frozen=True)
class CheckpointInfo:
    """Immutable metadata for a saved checkpoint.

    Attributes:
        step: Global training step number.
        epoch: Training epoch number.
        path: Filesystem path to checkpoint file.
        timestamp: Unix time when checkpoint was saved.
        checksum: SHA-256 hex digest of checkpoint data.
        metrics: Optional training metrics at checkpoint time.
    """

    step: int
    epoch: int
    path: Path
    timestamp: float
    checksum: str
    metrics: Dict[str, float] = field(default_factory=dict)


@dataclass
class TrainingState:
    """Encapsulates all state needed to resume training.

    Attributes:
        model_state: Model parameter dict (numpy arrays or similar).
        optimizer_state: Optimizer state dict.
        step: Current global step.
        epoch: Current epoch.
        metrics: Latest training metrics.
        rng_state: Random number generator state for reproducibility.
    """

    model_state: Dict[str, Any]
    optimizer_state: Dict[str, Any]
    step: int
    epoch: int
    metrics: Dict[str, float] = field(default_factory=dict)
    rng_state: Optional[Dict[str, Any]] = None


class CheckpointCorruptError(Exception):
    """Raised when a checkpoint fails integrity validation."""


class CheckpointNotFoundError(FileNotFoundError):
    """Raised when a requested checkpoint does not exist."""


class CheckpointManager:
    """Manages training checkpoint lifecycle with fault tolerance.

    Handles saving, loading, retention, and recovery of training checkpoints.
    Writes are atomic (write to temp, then rename) to prevent corruption
    from process crashes mid-write.

    Attributes:
        checkpoint_dir: Directory where checkpoints are stored.
        max_checkpoints: Maximum number of checkpoints to retain.
    """

    def __init__(
        self,
        checkpoint_dir: str,
        max_checkpoints: int = DEFAULT_MAX_CHECKPOINTS,
    ) -> None:
        """Initialize the checkpoint manager.

        Args:
            checkpoint_dir: Directory for storing checkpoints.
            max_checkpoints: Maximum retained checkpoints (oldest pruned first).

        Raises:
            ValueError: If max_checkpoints < 1.
        """
        if max_checkpoints < 1:
            raise ValueError(
                f"max_checkpoints must be >= 1, got {max_checkpoints}"
            )

        self._checkpoint_dir = Path(checkpoint_dir)
        self._checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self._max_checkpoints = max_checkpoints
        self._history: List[CheckpointInfo] = []

        # Scan existing checkpoints on init
        self._scan_existing_checkpoints()

        logger.info(
            "CheckpointManager initialized: dir=%s, max_keep=%d, found=%d existing",
            self._checkpoint_dir, max_checkpoints, len(self._history),
        )

    @property
    def checkpoint_dir(self) -> Path:
        """Return the checkpoint directory path."""
        return self._checkpoint_dir

    @property
    def max_checkpoints(self) -> int:
        """Return the maximum number of retained checkpoints."""
        return self._max_checkpoints

    @property
    def history(self) -> List[CheckpointInfo]:
        """Return list of saved checkpoint metadata, oldest first."""
        return list(self._history)

    def save(
        self,
        state: TrainingState,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> CheckpointInfo:
        """Save a training checkpoint atomically.

        Writes checkpoint to a temporary file then renames for atomicity.
        Prunes oldest checkpoints if retention limit exceeded.

        Args:
            state: Training state to checkpoint.
            extra_metadata: Optional additional metadata to store.

        Returns:
            CheckpointInfo describing the saved checkpoint.

        Raises:
            OSError: If checkpoint directory is not writable.
        """
        checkpoint_path = self._build_checkpoint_path(state.step)
        temp_path = checkpoint_path.with_suffix(
            checkpoint_path.suffix + TEMP_SUFFIX
        )

        logger.info(
            "Saving checkpoint: step=%d, epoch=%d", state.step, state.epoch
        )

        data = self._serialize_state(state)
        checksum = self._compute_checksum(data)

        self._atomic_write(temp_path, checkpoint_path, data)

        metadata = self._save_metadata(
            checkpoint_path, state, checksum, extra_metadata
        )

        info = CheckpointInfo(
            step=state.step,
            epoch=state.epoch,
            path=checkpoint_path,
            timestamp=metadata["timestamp"],
            checksum=checksum,
            metrics=state.metrics,
        )
        self._history.append(info)

        self._prune_old_checkpoints()

        logger.info(
            "Checkpoint saved: step=%d, size=%d bytes, checksum=%s",
            state.step, len(data), checksum[:12],
        )
        return info

    def load(self, step: Optional[int] = None) -> TrainingState:
        """Load a training checkpoint.

        Args:
            step: Specific step to load. If None, loads the latest.

        Returns:
            Restored TrainingState.

        Raises:
            CheckpointNotFoundError: If no checkpoint exists for the step.
            CheckpointCorruptError: If checkpoint fails integrity check.
        """
        if step is None:
            step = self.latest_step()
            if step == -1:
                raise CheckpointNotFoundError("No checkpoints found")

        checkpoint_path = self._build_checkpoint_path(step)
        if not checkpoint_path.exists():
            raise CheckpointNotFoundError(
                f"No checkpoint at step {step}: {checkpoint_path}"
            )

        logger.info("Loading checkpoint: step=%d", step)
        return self._load_and_validate(checkpoint_path, step)

    def _load_and_validate(
        self, checkpoint_path: Path, step: int
    ) -> TrainingState:
        """Load checkpoint file and validate its integrity.

        Args:
            checkpoint_path: Path to the checkpoint file.
            step: Expected step number.

        Returns:
            Validated TrainingState.

        Raises:
            CheckpointCorruptError: If data fails integrity check.
        """
        data = checkpoint_path.read_bytes()

        stored_checksum = self._load_stored_checksum(checkpoint_path)
        if stored_checksum is not None:
            actual_checksum = self._compute_checksum(data)
            if actual_checksum != stored_checksum:
                raise CheckpointCorruptError(
                    f"Checksum mismatch at step {step}: "
                    f"expected {stored_checksum[:12]}, got {actual_checksum[:12]}"
                )

        # nosec B301 - loading from trusted local checkpoint directory only
        state = pickle.loads(data)  # nosec B301
        logger.info("Loaded checkpoint: step=%d, epoch=%d", state.step, state.epoch)
        return state

    def latest_step(self) -> int:
        """Get the step number of the most recent checkpoint.

        Returns:
            Latest step number, or -1 if no checkpoints exist.
        """
        if self._history:
            return self._history[-1].step
        return self._find_latest_step_from_disk()

    def _find_latest_step_from_disk(self) -> int:
        """Scan disk for the latest checkpoint step.

        Returns:
            Latest step number found, or -1 if none.
        """
        steps = self._list_checkpoint_steps()
        return max(steps) if steps else -1

    def _list_checkpoint_steps(self) -> List[int]:
        """List all checkpoint step numbers from disk.

        Returns:
            Sorted list of step numbers.
        """
        steps: List[int] = []
        for path in self._checkpoint_dir.glob(
            f"{CHECKPOINT_PREFIX}_*{CHECKPOINT_EXTENSION}"
        ):
            step = _parse_step_from_filename(path.name)
            if step is not None:
                steps.append(step)
        return sorted(steps)

    def list_checkpoints(self) -> List[CheckpointInfo]:
        """List all available checkpoints with metadata.

        Returns:
            List of CheckpointInfo, sorted by step ascending.
        """
        return sorted(self._history, key=lambda c: c.step)

    def delete(self, step: int) -> bool:
        """Delete a specific checkpoint.

        Args:
            step: Step number of the checkpoint to delete.

        Returns:
            True if deleted, False if not found.
        """
        checkpoint_path = self._build_checkpoint_path(step)
        meta_path = checkpoint_path.with_suffix(METADATA_EXTENSION)

        deleted = False
        for path in (checkpoint_path, meta_path):
            if path.exists():
                path.unlink()
                deleted = True

        self._history = [c for c in self._history if c.step != step]
        if deleted:
            logger.info("Deleted checkpoint at step %d", step)
        return deleted

    def _build_checkpoint_path(self, step: int) -> Path:
        """Build the filesystem path for a checkpoint at a given step.

        Args:
            step: Training step number.

        Returns:
            Path to the checkpoint file.
        """
        filename = f"{CHECKPOINT_PREFIX}_{step:08d}{CHECKPOINT_EXTENSION}"
        return self._checkpoint_dir / filename

    def _serialize_state(self, state: TrainingState) -> bytes:
        """Serialize training state to bytes.

        Args:
            state: Training state to serialize.

        Returns:
            Pickled bytes representation.
        """
        return pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL)

    def _compute_checksum(self, data: bytes) -> str:
        """Compute SHA-256 checksum of data.

        Args:
            data: Raw bytes to hash.

        Returns:
            Hex digest of the SHA-256 hash.
        """
        return hashlib.sha256(data).hexdigest()

    def _atomic_write(
        self, temp_path: Path, final_path: Path, data: bytes
    ) -> None:
        """Write data atomically via temp file + rename.

        Args:
            temp_path: Temporary write path.
            final_path: Final destination path.
            data: Bytes to write.
        """
        temp_path.write_bytes(data)
        temp_path.rename(final_path)

    def _save_metadata(
        self,
        checkpoint_path: Path,
        state: TrainingState,
        checksum: str,
        extra_metadata: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Save checkpoint metadata as JSON sidecar file.

        Args:
            checkpoint_path: Path to the checkpoint file.
            state: Training state.
            checksum: SHA-256 checksum.
            extra_metadata: Additional metadata.

        Returns:
            The metadata dict that was written.
        """
        meta_path = checkpoint_path.with_suffix(METADATA_EXTENSION)
        metadata: Dict[str, Any] = {
            "step": state.step,
            "epoch": state.epoch,
            "timestamp": time.time(),
            "checksum": checksum,
            "metrics": state.metrics,
        }
        if extra_metadata:
            metadata["extra"] = extra_metadata

        meta_path.write_text(json.dumps(metadata, indent=2))
        return metadata

    def _load_stored_checksum(self, checkpoint_path: Path) -> Optional[str]:
        """Load the stored checksum from the metadata sidecar.

        Args:
            checkpoint_path: Path to the checkpoint file.

        Returns:
            Stored checksum string, or None if metadata not found.
        """
        meta_path = checkpoint_path.with_suffix(METADATA_EXTENSION)
        if not meta_path.exists():
            return None
        try:
            meta = json.loads(meta_path.read_text())
            return meta.get("checksum")
        except (json.JSONDecodeError, KeyError):
            logger.warning("Could not read metadata: %s", meta_path)
            return None

    def _prune_old_checkpoints(self) -> None:
        """Remove oldest checkpoints exceeding the retention limit."""
        while len(self._history) > self._max_checkpoints:
            oldest = self._history.pop(0)
            self.delete(oldest.step)
            logger.info(
                "Pruned checkpoint step=%d (retention limit=%d)",
                oldest.step, self._max_checkpoints,
            )

    def _scan_existing_checkpoints(self) -> None:
        """Scan the checkpoint directory for existing checkpoints."""
        for step in self._list_checkpoint_steps():
            checkpoint_path = self._build_checkpoint_path(step)
            meta_path = checkpoint_path.with_suffix(METADATA_EXTENSION)

            info = self._load_checkpoint_info(step, checkpoint_path, meta_path)
            if info is not None:
                self._history.append(info)

        self._history.sort(key=lambda c: c.step)

    def _load_checkpoint_info(
        self,
        step: int,
        checkpoint_path: Path,
        meta_path: Path,
    ) -> Optional[CheckpointInfo]:
        """Load checkpoint info from metadata or file stats.

        Args:
            step: Checkpoint step.
            checkpoint_path: Path to checkpoint file.
            meta_path: Path to metadata sidecar.

        Returns:
            CheckpointInfo if loadable, None otherwise.
        """
        timestamp = checkpoint_path.stat().st_mtime
        checksum = ""
        epoch = 0
        metrics: Dict[str, float] = {}

        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text())
                timestamp = meta.get("timestamp", timestamp)
                checksum = meta.get("checksum", "")
                epoch = meta.get("epoch", 0)
                metrics = meta.get("metrics", {})
            except (json.JSONDecodeError, KeyError):
                pass

        return CheckpointInfo(
            step=step,
            epoch=epoch,
            path=checkpoint_path,
            timestamp=timestamp,
            checksum=checksum,
            metrics=metrics,
        )


def _parse_step_from_filename(filename: str) -> Optional[int]:
    """Extract step number from checkpoint filename.

    Args:
        filename: Checkpoint filename (e.g., 'checkpoint_00001000.pkl').

    Returns:
        Step number if parseable, None otherwise.
    """
    if not filename.startswith(CHECKPOINT_PREFIX):
        return None
    try:
        stem = Path(filename).stem  # 'checkpoint_00001000'
        step_str = stem.split("_", 1)[1]
        return int(step_str)
    except (IndexError, ValueError):
        return None
