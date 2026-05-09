# FoodLMM: A Versatile Food Assistant using Large Multi-modal Model

FoodLMM is a powerful multi-modal large model designed for food-related tasks. It supports food recognition, segmentation, recipe reasoning, nutrition analysis, and natural language dialogue.

---

## Features

- Food image recognition and segmentation
- Recipe understanding and reasoning
- Nutrition information analysis
- Natural language food assistant dialogue
- Two-stage stable training pipeline
- Easy local deployment

---

## Project Structure

- evaluate/          Evaluation scripts
- examples/          Sample inputs and outputs
- food_imgs/         Food image examples
- model/             Model architecture
- resources/         Configuration files
- runs/              Training logs and checkpoints
- utils/             Helper functions
- merge_lora_weights_and_save_hf_model.py
- online_demo.py
- requirements.txt
- train_config_Stage1.yaml
- train_config_Stage2.yaml
- train_ds_Stage1.py
- train_ds_Stage2.py

---

## Datasets

FoodLMM uses multiple public food datasets:

- FoodSeg103
- UECFOODPIXCOMPLETE
- VireoFood172
- Recipe1M
- Nutrition5k

---

## Installation

pip install -r requirements.txt
pip install flash-attn --no-build-isolation

---

## Training

### Stage 1 Training

1. Download LISA-7B-v1-explanatory and SAM ViT-H pretrained weights
2. Set weight paths in train_config_Stage1.yaml
3. Run training:

deepspeed --master_port=XXX train_ds_Stage1.py --cfg_file=train_config_Stage1.yaml

#### Weight Merging (if needed)

cd ./runs/EXP_NAME/ckpt_model
python zero_to_fp32.py . ../pytorch_model.bin

CUDA_VISIBLE_DEVICES="" python merge_lora_weights_and_save_hf_model.py   --cfg_file=train_config.yaml   --weight="PATH_TO_pytorch_model.bin"   --save_path="PATH_TO_SAVED_MODEL"

### Stage 2 Training

deepspeed --master_port=XXX train_ds_Stage2.py --cfg_file=train_config_Stage2.yaml

---

## Local Deployment

CUDA_VISIBLE_DEVICES=0 python online_demo.py --version='PATH_TO_FoodLMM_Chat'

---

## Acknowledgement

This project is built upon LISA.
Datasets are from Nutrition5k and FoodSeg103.
Annotations are generated with GPT-4.
