#!/bin/bash
set -x

# 环境设置 - 使用 verl 环境
export PYTHONPATH=/ThetaAI/wenna/DoctorAgent-RL-new:/ThetaAI/wenna/DoctorAgent-RL-new/verl:$PYTHONPATH
PYTHON=/ThetaAI/lxt/envs/verl/bin/python
TORCHRUN=/ThetaAI/lxt/envs/verl/bin/torchrun

# 使用空闲的4张GPU
export CUDA_VISIBLE_DEVICES=1,5,6,7

cd /ThetaAI/wenna/DoctorAgent-RL-new

save_path=/ThetaAI/wenna/DoctorAgent-RL-new/sft_output
mkdir -p $save_path

$TORCHRUN --standalone --nnodes=1 --nproc_per_node=4 \
     -m ragen.trainer.fsdp_sft_trainer \
    data.train_files=data/MTMedDialog_sft_train.parquet \
    data.val_files=data/MTMedDialog_sft_val.parquet \
    data.prompt_key=prompt \
    data.response_key=response \
    data.max_length=6784 \
    optim.lr=1e-4 \
    data.train_batch_size=128 \
    data.micro_batch_size=4 \
    +data.with_thinking=False \
    model.partial_pretrain=/ThetaAI/models/Qwen2.5-7B-Instruct \
    trainer.default_local_dir=$save_path \
    trainer.experiment_name=med_dialogue-sft-thinking-lora-Qwen2.5-7B-Instruct \
    trainer.project_name=Medical-Dialogue \
    "trainer.logger=['console','wandb']" \
    trainer.total_epochs=3 \
    trainer.default_hdfs_dir=null \
    trainer.validate_before_training=True \
    model.lora_rank=64 \
    model.lora_alpha=32 \
    model.target_modules=all-linear \
    model.enable_gradient_checkpointing=True \
    2>&1 | tee $save_path/train.log

$PYTHON sft/utils/merge_lora.py \
    --base_model_name /ThetaAI/models/Qwen2.5-7B-Instruct \
    --lora_model_path $save_path \
    --output_path /ThetaAI/wenna/DoctorAgent-RL-new/DoctorLLM-7B-SFT-1000-thinking
