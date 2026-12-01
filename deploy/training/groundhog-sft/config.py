"""Training job for the groundhog-1 fire-status gate. Build the folder with deploy/assemble.py groundhog-sft (it copies
the rows from prepare_rows.py into rows/), then `truss train push config.py` from deploy/build/groundhog-sft."""
import os

from truss.base.truss_config import AcceleratorSpec
from truss_train import CacheConfig, CheckpointingConfig, Compute, Image, Runtime, TrainingJob, TrainingProject

training_job = TrainingJob(
    image=Image(base_image="pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel"),
    # a full fine-tune of the 26B model holds about 416 GB of weights, gradients and optimizer state, so it needs 8 GPUs
    # of 80 GB, or 4 of 180 GB. The Base Labs recipe uses 8 H100s; our run used 4 B200s (GPU_TYPE=B200 GPU_COUNT=4),
    # the B200 quota we had. The step size does not depend on the GPU count: every step averages over the same rows.
    compute=Compute(accelerator=AcceleratorSpec(accelerator=os.environ.get("GPU_TYPE", "H100"),
                                                count=int(os.environ.get("GPU_COUNT", "8")))),
    runtime=Runtime(
        start_commands=["bash run_baseten.sh"],
        # ACCUM_ROWS: rows per optimizer step (64 in the first run, which gave only 7 steps; 16 for the tiles16 run)
        environment_variables={"LR": os.environ.get("LR", "1e-6"), "ACCUM_ROWS": os.environ.get("ACCUM_ROWS", "64")},
        cache_config=CacheConfig(enabled=True),
        checkpointing_config=CheckpointingConfig(enabled=True),
    ),
)

training_project = TrainingProject(name="groundhog-fire-gate", job=training_job)
