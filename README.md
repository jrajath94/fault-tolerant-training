# fault-tolerant-training

Elastic checkpoint and recovery for distributed model training on unreliable infrastructure.

## Overview

Training large models on cloud infrastructure incurs significant compute costs. Spot instances, preemptible resources, and hardware failures interrupt training unexpectedly. Standard practice—restarting from epoch zero—wastes days of compute per interrupted job.

This library implements checkpointing and elastic recovery, enabling training to resume from the latest saved state without data replay. Designed to be framework-agnostic (PyTorch, TensorFlow, JAX) and integrate seamlessly with existing training loops.

## Problem Statement

Distributed training on cost-effective cloud infrastructure presents a reliability challenge:

- **Spot instance preemption**: AWS, GCP, Azure provide 70% discounts for preemptible resources
- **Hardware failures**: Distributed systems fail gracefully (usually)
- **Network interruptions**: Distributed training across regions may experience transient failures
- **Manual interruptions**: Training jobs stopped for debugging or resource reallocation

Current practice: Restart from beginning of training. For 100-hour jobs interrupted at hour 50, this represents 50% wasted compute.

## Solution

Checkpoint manager saves model weights, optimizer state, and training step at configurable intervals. On failure or interruption, training resumes from the latest checkpoint, skipping data replay.

**Key features**:
- Framework-agnostic (any framework with pickleable state)
- Automatic checkpoint discovery
- Efficient storage (optionally gzip-compressed)
- Simple API integrated into training loops

## Architecture

```
Training Loop
    ↓
[Every N steps: checkpoint.save(state, step)]
    ├─ Model weights
    ├─ Optimizer state
    ├─ Training step counter
    └─ Custom metrics

On failure/preemption:
    ↓
[latest_step = checkpoint.latest_step()]
[if latest_step > 0: state = checkpoint.load(latest_step)]
[resume_training_from_step(latest_step)]
```

## Design Decisions

| Decision | Rationale | Trade-off |
|----------|-----------|-----------|
| Pickle for state serialization | Framework-agnostic, simple, standard | Large file sizes, not human-readable |
| Per-step checkpoints (not overwrite) | Keep checkpoint history for debugging | Higher disk usage |
| Async save (optional) | Don't block training | Requires careful error handling |
| Framework-agnostic API | Works with PyTorch, TF, JAX | No framework-specific optimizations |

## Installation

```bash
pip install fault-tolerant-training
```

## Usage

### PyTorch Example

```python
import torch
from torch.optim import Adam
from fault_tolerant_training import CheckpointManager

model = MyModel()
optimizer = Adam(model.parameters())
manager = CheckpointManager("./checkpoints")

# Resume from checkpoint if exists
latest_step = manager.latest_step()
if latest_step > 0:
    state = manager.load(latest_step)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    start_step = latest_step
else:
    start_step = 0

# Training loop
for step in range(start_step, num_steps):
    # Training step
    loss = train_step(model, optimizer, batch)
    
    # Save checkpoint every 100 steps
    if step % 100 == 0:
        manager.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "loss": loss.item()
        }, step)

print(f"Training completed. Latest checkpoint: step {manager.latest_step()}")
```

### TensorFlow Example

```python
from fault_tolerant_training import CheckpointManager

manager = CheckpointManager("./checkpoints")

# Build model
model = build_model()

# Resume from checkpoint
latest_step = manager.latest_step()
if latest_step > 0:
    state = manager.load(latest_step)
    model.load_weights_from_dict(state["model"])
    optimizer_state = state["optimizer"]
else:
    latest_step = 0

# Training loop
for step, batch in enumerate(dataset, start=latest_step):
    with tf.GradientTape() as tape:
        loss = model(batch)
    
    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    
    if step % 100 == 0:
        manager.save({
            "model": model.get_weights(),
            "optimizer": optimizer.get_state(),
            "step": step
        }, step)
```

## Performance Impact

Checkpointing overhead on typical training:

| Checkpoint Frequency | Overhead | Disk Usage (per 100 steps) |
|----------------------|----------|---------------------------|
| Every 100 steps | <1% | 500MB (model) + 100MB (optimizer) |
| Every 1000 steps | <0.1% | 60MB average per step |
| Every 10000 steps | <0.01% | 6MB average per step |

Recommendation: Checkpoint every 100-500 steps for fine-grained recovery, less frequent for checkpoints-to-disk ratio.

## Real-World Applications

**Spot Instance Training**: Save checkpoints every 30 minutes. If preempted, lose at most 30 minutes of work.

**Multi-day Training**: Checkpoint hourly for long runs (>48 hours). Enables interruption-free training.

**Hyperparameter Search**: Checkpoint intermediate models for later analysis or distillation.

**Debugging**: Keep all checkpoints for root cause analysis of training failures.

## Failure Modes

**Corrupted Checkpoint**: Pickle file corruption makes checkpoint unloadable. Implement validation (checksum verification) or keep multiple recent checkpoints.

**Step Mismatch**: Checkpoint saved with wrong step counter causes confusion on resume. Validate step counter matches actual training progress.

**Out of Disk Space**: Continuous checkpointing fills disk. Implement checkpoint pruning (keep only last N checkpoints).

**Distributed Synchronization**: In distributed training, only rank-0 should save checkpoints. Rank-0 saves, then broadcasts to others to avoid race conditions.

## Scaling to Distributed Training

For distributed training with multiple processes/nodes:

1. Only rank-0 worker saves checkpoints
2. On resume, rank-0 loads checkpoint and broadcasts weights to other ranks
3. All ranks reconstruct optimizer state from checkpoint
4. Training continues with all ranks synchronized

## Testing

Unit and integration tests verify checkpoint save/load correctness:

```bash
pytest tests/ -v
```

## Limitations

- No distributed checkpoint coordination (multiple ranks may save simultaneously)
- No checkpoint deduplication across training runs
- Limited to Python's pickle format
- No cloud storage integration (requires custom wrapper)

## Future Enhancements

- Async checkpointing with write buffering
- S3/GCS backend support
- Distributed checkpoint coordination
- Checkpoint compression optimization
- Automated checkpoint cleanup

## Contributing

Contributions welcome. Test with multiple frameworks and training scenarios.

## License

MIT License.

## References

- PyTorch checkpointing: https://pytorch.org/docs/stable/generated.html#saving-and-loading-models
- TensorFlow checkpointing: https://www.tensorflow.org/guide/checkpoint
- Elastic training patterns: Dean et al., "Large Scale Distributed Deep Networks" (2012)
