"""Training job for the d3 fire-status gate. Build the folder with deploy/assemble.py d3-sft (it copies the rows from
prepare_rows.py into rows/), then `truss train push config.py` from deploy/build/d3-sft."""
import os

from truss.base.truss_config import AcceleratorSpec
from truss_train import CacheConfig, CheckpointingConfig, Compute, Image, Runtime, TrainingJob, TrainingProject

training_job = TrainingJob(
    # the same torch as the d3 deployment (deploy/models/d3-rtx6000: torch 2.11.0, transformers 5.17.0)
    image=Image(base_image="pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel"),
    # LoRA on the 27B model in BF16: 52 GB of frozen weights, 1.7 GB of adapters, gradients and Adam state, and
    # roughly 10 to 20 GB of activations for one 10,800-token row with gradient checkpointing (README.md has the
    # breakdown), so one 180 GB B200 has room to spare. One 80 GB H100 is too tight to rely on.
    compute=Compute(accelerator=AcceleratorSpec(accelerator=os.environ.get("GPU_TYPE", "B200"),
                                                count=int(os.environ.get("GPU_COUNT", "1")))),
    runtime=Runtime(
        start_commands=["bash run_baseten.sh"],
        # set when pushing, with run.sh's defaults; EXTRA_ARGS passes more train_d3.py flags, for example a smoke run:
        # --max-train-rows 16 --max-eval-rows 8
        environment_variables={
            **{k: os.environ.get(k, d) for k, d in (("LR", "1e-4"), ("EPOCHS", "1"), ("ACCUM", "8"), ("LORA_R", "16"),
                                                       ("LORA_ALPHA", "32"), ("BRIER", "1.0"))},
            "EXTRA_ARGS": os.environ.get("EXTRA_ARGS", ""),
        },
        cache_config=CacheConfig(enabled=True),
        checkpointing_config=CheckpointingConfig(enabled=True),
    ),
)

training_project = TrainingProject(name="d3-fire-gate", job=training_job)
