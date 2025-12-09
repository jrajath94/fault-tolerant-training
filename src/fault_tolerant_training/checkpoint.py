import pickle
import os
from typing import Any, Dict

class CheckpointManager:
    def __init__(self, checkpoint_dir: str):
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)
    
    def save(self, state: Dict[str, Any], step: int) -> None:
        """Save checkpoint."""
        path = os.path.join(self.checkpoint_dir, f"checkpoint_{step}.pkl")
        with open(path, 'wb') as f:
            pickle.dump(state, f)
    
    def load(self, step: int) -> Dict[str, Any]:
        """Load checkpoint."""
        path = os.path.join(self.checkpoint_dir, f"checkpoint_{step}.pkl")
        with open(path, 'rb') as f:
            return pickle.load(f)
    
    def latest_step(self) -> int:
        """Get latest checkpoint step."""
        files = [f for f in os.listdir(self.checkpoint_dir) if f.startswith("checkpoint_")]
        if not files:
            return 0
        return max(int(f.split("_")[1].split(".")[0]) for f in files)
