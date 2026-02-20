"""Tests for fault-tolerant training checkpoint manager."""

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

from fault_tolerant_training.checkpoint import (
    CheckpointManager,
    CheckpointInfo,
    TrainingState,
    CheckpointCorruptError,
    CheckpointNotFoundError,
    _parse_step_from_filename,
)


@pytest.fixture
def temp_dir():
    """Create a temporary directory for checkpoint storage."""
    dirpath = tempfile.mkdtemp()
    yield dirpath
    shutil.rmtree(dirpath, ignore_errors=True)


@pytest.fixture
def manager(temp_dir: str) -> CheckpointManager:
    """Create a CheckpointManager with a temp directory."""
    return CheckpointManager(checkpoint_dir=temp_dir, max_checkpoints=3)


def _make_state(
    step: int, epoch: int = 1, loss: float = 0.5
) -> TrainingState:
    """Build a test TrainingState."""
    return TrainingState(
        model_state={"weights": np.random.randn(10, 10)},
        optimizer_state={"lr": 0.001, "momentum": np.array([0.9])},
        step=step,
        epoch=epoch,
        metrics={"loss": loss, "accuracy": 1.0 - loss},
    )


class TestCheckpointManagerInit:
    """Tests for CheckpointManager initialization."""

    def test_creates_directory(self, temp_dir: str) -> None:
        """Checkpoint directory is created if it doesn't exist."""
        new_dir = Path(temp_dir) / "nested" / "checkpoints"
        manager = CheckpointManager(str(new_dir))

        assert new_dir.exists()
        assert new_dir.is_dir()

    def test_invalid_max_checkpoints_raises(self, temp_dir: str) -> None:
        """max_checkpoints < 1 raises ValueError."""
        with pytest.raises(ValueError, match="max_checkpoints"):
            CheckpointManager(temp_dir, max_checkpoints=0)

    def test_scans_existing_checkpoints(self, temp_dir: str) -> None:
        """Manager scans for existing checkpoints on init."""
        mgr1 = CheckpointManager(temp_dir, max_checkpoints=5)
        mgr1.save(_make_state(100))
        mgr1.save(_make_state(200))

        # New manager scans existing checkpoints
        mgr2 = CheckpointManager(temp_dir, max_checkpoints=5)
        assert mgr2.latest_step() == 200
        assert len(mgr2.history) == 2


class TestSaveCheckpoint:
    """Tests for saving checkpoints."""

    def test_save_creates_files(self, manager: CheckpointManager) -> None:
        """Saving creates both .pkl and .meta.json files."""
        state = _make_state(step=100)
        info = manager.save(state)

        assert info.path.exists()
        meta_path = info.path.with_suffix(".meta.json")
        assert meta_path.exists()

    def test_save_returns_correct_info(
        self, manager: CheckpointManager
    ) -> None:
        """CheckpointInfo has correct step, epoch, and non-empty checksum."""
        state = _make_state(step=500, epoch=3)
        info = manager.save(state)

        assert info.step == 500
        assert info.epoch == 3
        assert len(info.checksum) == 64  # SHA-256 hex
        assert info.timestamp > 0

    def test_save_multiple_checkpoints(
        self, manager: CheckpointManager
    ) -> None:
        """Multiple saves accumulate in history."""
        manager.save(_make_state(100))
        manager.save(_make_state(200))
        manager.save(_make_state(300))

        assert len(manager.history) == 3

    def test_save_with_extra_metadata(
        self, manager: CheckpointManager
    ) -> None:
        """Extra metadata is stored in the sidecar JSON."""
        state = _make_state(step=100)
        info = manager.save(state, extra_metadata={"note": "best model"})

        meta_path = info.path.with_suffix(".meta.json")
        meta = json.loads(meta_path.read_text())
        assert meta["extra"]["note"] == "best model"

    @pytest.mark.parametrize("step", [0, 1, 999999])
    def test_save_various_steps(
        self, manager: CheckpointManager, step: int
    ) -> None:
        """Checkpoints can be saved at any step number."""
        info = manager.save(_make_state(step=step))
        assert info.step == step

    def test_save_preserves_numpy_arrays(
        self, manager: CheckpointManager
    ) -> None:
        """Numpy arrays in model state survive save/load roundtrip."""
        weights = np.random.randn(5, 5)
        state = TrainingState(
            model_state={"w": weights},
            optimizer_state={},
            step=1,
            epoch=1,
        )
        manager.save(state)
        loaded = manager.load(step=1)

        np.testing.assert_array_almost_equal(
            loaded.model_state["w"], weights
        )


class TestLoadCheckpoint:
    """Tests for loading checkpoints."""

    def test_load_specific_step(self, manager: CheckpointManager) -> None:
        """Load a specific checkpoint by step number."""
        manager.save(_make_state(step=100, loss=0.5))
        manager.save(_make_state(step=200, loss=0.3))

        loaded = manager.load(step=100)
        assert loaded.step == 100
        assert loaded.metrics["loss"] == 0.5

    def test_load_latest(self, manager: CheckpointManager) -> None:
        """Loading without step argument returns the latest."""
        manager.save(_make_state(step=100))
        manager.save(_make_state(step=200))

        loaded = manager.load()
        assert loaded.step == 200

    def test_load_nonexistent_step_raises(
        self, manager: CheckpointManager
    ) -> None:
        """Loading a non-existent step raises CheckpointNotFoundError."""
        with pytest.raises(CheckpointNotFoundError):
            manager.load(step=999)

    def test_load_empty_raises(self, manager: CheckpointManager) -> None:
        """Loading from empty directory raises CheckpointNotFoundError."""
        with pytest.raises(CheckpointNotFoundError, match="No checkpoints"):
            manager.load()

    def test_load_detects_corruption(
        self, manager: CheckpointManager
    ) -> None:
        """Corrupted checkpoint data triggers CheckpointCorruptError."""
        info = manager.save(_make_state(step=100))

        # Corrupt the checkpoint file
        info.path.write_bytes(b"corrupted data here")

        with pytest.raises(CheckpointCorruptError, match="Checksum mismatch"):
            manager.load(step=100)


class TestRetentionPolicy:
    """Tests for checkpoint pruning and retention."""

    def test_prunes_oldest_when_over_limit(self, temp_dir: str) -> None:
        """Oldest checkpoint is pruned when exceeding max_checkpoints."""
        mgr = CheckpointManager(temp_dir, max_checkpoints=2)
        mgr.save(_make_state(100))
        mgr.save(_make_state(200))
        mgr.save(_make_state(300))

        # Only 2 should remain
        assert len(mgr.history) == 2
        steps = [c.step for c in mgr.history]
        assert 100 not in steps
        assert 200 in steps
        assert 300 in steps

    def test_delete_specific_checkpoint(
        self, manager: CheckpointManager
    ) -> None:
        """Delete removes checkpoint files and history entry."""
        manager.save(_make_state(100))
        manager.save(_make_state(200))

        assert manager.delete(100) is True
        assert len(manager.history) == 1
        assert manager.history[0].step == 200

    def test_delete_nonexistent_returns_false(
        self, manager: CheckpointManager
    ) -> None:
        """Deleting a non-existent checkpoint returns False."""
        assert manager.delete(999) is False


class TestLatestStep:
    """Tests for latest_step detection."""

    def test_latest_step_empty(self, manager: CheckpointManager) -> None:
        """Empty directory returns -1."""
        assert manager.latest_step() == -1

    def test_latest_step_after_saves(
        self, manager: CheckpointManager
    ) -> None:
        """Latest step reflects the most recent save."""
        manager.save(_make_state(50))
        manager.save(_make_state(150))

        assert manager.latest_step() == 150


class TestParseStepFromFilename:
    """Tests for filename parsing utility."""

    @pytest.mark.parametrize(
        "filename,expected",
        [
            ("checkpoint_00000100.pkl", 100),
            ("checkpoint_00001000.pkl", 1000),
            ("checkpoint_00000000.pkl", 0),
            ("not_a_checkpoint.pkl", None),
            ("checkpoint_bad.pkl", None),
        ],
    )
    def test_parse_step(
        self, filename: str, expected: int | None
    ) -> None:
        """Step parsing handles valid and invalid filenames."""
        assert _parse_step_from_filename(filename) == expected


class TestListCheckpoints:
    """Tests for listing checkpoints."""

    def test_list_returns_sorted(self, manager: CheckpointManager) -> None:
        """List returns checkpoints sorted by step."""
        manager.save(_make_state(300))
        manager.save(_make_state(100))
        manager.save(_make_state(200))

        checkpoints = manager.list_checkpoints()
        steps = [c.step for c in checkpoints]
        assert steps == sorted(steps)
