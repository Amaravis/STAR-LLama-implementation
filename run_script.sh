#!/bin/bash
#SBATCH -N 1
#SBATCH -c 16
#SBATCH -p general
#SBATCH -q public
#SBATCH --gpus=1
#SBATCH --mem=20G
#SBATCH -t 02:00:00
#SBATCH -o ./log.txt
#SBATCH -e ./log.txt

export HF_HOME=/scratch/svaidy33/hf_cache

cd  /scratch/svaidy33/nlp_proj
module load mamba
source activate gemma-code
module load cuda-11.8.0-gcc-12.1.0
python -u generate_records.py