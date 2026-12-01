"""Training job for the Qwen3.8-27B flames-probe LoRA. Build the folder with deploy/assemble.py qwen-probe --rows <dir>
(it copies the rows from training/qwen-probe/prepare_rows.py into rows/), then `truss train push config.py` from
deploy/build/qwen-probe."""
import os

from truss.base.truss_config import AcceleratorSpec
from truss_train import CacheConfig, CheckpointingConfig, Compute, Image, Runtime, TrainingJob, TrainingProject

training_job = TrainingJob(
    # the same torch as the d3 job, which trained the same Qwen3.5 architecture with transformers 5.17.0
    image=Image(base_image="pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel"),
    # LoRA on the 27B model in BF16: 54.7 GB of frozen weights, 1.9 GB of adapters, gradients and Adam state, and under
    # 2 GB of activations for one row of about 800 tokens with gradient checkpointing (training/qwen-probe/README.md
    # has the breakdown). One B200 by default; one 80 GB H100 also fits (GPU_TYPE=H100).
    compute=Compute(accelerator=AcceleratorSpec(accelerator=os.environ.get("GPU_TYPE", "B200"),
                                                count=int(os.environ.get("GPU_COUNT", "1")))),
    runtime=Runtime(
        start_commands=["bash run_baseten.sh"],
        # set when pushing; the defaults are the settings fixed before any run. EXTRA_ARGS passes more
        # train_qwen_probe.py flags, for example a smoke run: --max-train-rows 32 --max-eval-rows 16
        environment_variables={
            **{k: os.environ.get(k, d) for k, d in (("LR", "2e-5"), ("EPOCHS", "1"), ("ROWS_PER_STEP", "16"),
                                                       ("WARMUP", "0.03"), ("LORA_R", "16"), ("LORA_ALPHA", "32"),
                                                       ("LORA_DROPOUT", "0.05"))},
            "EXTRA_ARGS": os.environ.get("EXTRA_ARGS", ""),
        },
        cache_config=CacheConfig(enabled=True),
        checkpointing_config=CheckpointingConfig(enabled=True),
    ),
)

training_project = TrainingProject(name="qwen-flames-probe", job=training_job)
