# fault_tolerant_training Module

Checkpoint/recovery for distributed training.

## Components

- **checkpoint.py**: Save/load operations
  - Pickle framework state (model, optimizer, metrics)
  - Stores step counter for resume
  - Optionally gzip-compresses for disk efficiency

- **recovery.py**: Resume logic
  - Detects latest checkpoint
  - Loads state and reconstructs iteration
  - Handles missing checkpoints gracefully

## Design Decisions

Why pickle instead of torch.save/tf.keras.save?
- Framework-agnostic: works with PyTorch, TF, JAX, numpy
- Standard format: no custom deserialization code

Trade-off: File size is larger. For production, consider checkpoint compression.

## Distributed Notes

In distributed training, only rank-0 saves to avoid race conditions. Other ranks wait for rank-0 to finish, then resume from the loaded state.
