# ANLP Assignment 3 - Results Report
## How to run code:
```
python scripts/finetuning/task1_bart_inference.py
python scripts/finetuning/task2_finetune_encoder_decoder.py
python scripts/finetuning/task3_instruction_tune.py

python scripts/finetuning/compute_metrics.py \
    --predictions <path to predictions> \
    --model-name <model name>

python -m sripts.moe.train \\
    --tokenizer google/t5-base \\
    --d_model 384 --n_heads 6 --n_layers 4 \\
    --router_type topk/hash --top_k 2 \\
    --batch_size 32 --grad_accum 2 \\
    --num_epochs 3 --lr 3e-4 \\
    --output_dir <path to output dir> \\
    --viz_out 

python -m scripts.moe.infer \\
    --ckpt <path to ckpt> \\
    --split test \\
    --save <path to output dir> \\
    --batch_size 16 --max_new_tokens 64
```

## Summary of Metrics
| Model             | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU    | BERTScore F1 | Compression Ratio | Extractiveness | SummaC |
| ----------------- | ------- | ------- | ------- | ------- | ------------ | ----------------- | -------------- | ------ |
| bart_baseline     | 0.4495  | 0.2155  | 0.3645  | 15.2364 | 0.9151       | 0.0924            | 0.6414         | 0.96   |
| encoder_decoder   | 0.3389  | 0.1167  | 0.2644  | 6.6632  | 0.8940       | 0.0778            | 0.7983         | 0.90   |
| instruction_model | 0.2395  | 0.0749  | 0.1774  | 3.3945  | 0.8677       | 0.2386            | 0.5788         | 0.61   |
| MOE Hash LB on    | 0.4721  | 0.2247  | 0.3812  | 16.8923 | 0.9210       | 0.0834            | 0.6537         | 0.97   |
| MOE TopK LB on    | 0.4847  | 0.2349  | 0.3995  | 17.5515 | 0.9217       | 0.0883            | 0.6658         | 0.98   |

## Hyperparametrs:
```
class TrainingConfig:
    learning_rate = 1e-5
    num_epochs = 3
    per_device_train_batch_size = 4
    per_device_eval_batch_size = 8
    gradient_accumulation_steps = 4
    warmup_steps = 500
    weight_decay = 0.01
    max_grad_norm = 1.0
    
    lora_r = 16
    lora_alpha = 32
    lora_dropout = 0.1
    
    max_input_length = 512
    max_output_length = 64
    num_beams = 4
    early_stopping = True
    seed = 42

class EncoderDecoderConfig(TrainingConfig):
    lora_target_modules = ["q", "v", "k", "o", "wi", "wo"]
    per_device_train_batch_size = 4
    per_device_eval_batch_size = 8

class InstructionModelConfig(TrainingConfig):
    lora_target_modules = ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    per_device_train_batch_size = 2
    per_device_eval_batch_size = 4


class MOEModelConfig:
    d_model = 512         
    n_heads = 8                   
    n_layers = 6                 
    d_ff = 2048                   
    
    num_experts = 8           
    top_k = 2                  
    
    batch_size = 16           
    grad_accum = 2               
    epochs_full = 8               
    
    lr = 2e-4                     
    max_src_len = 512             
    max_tgt_len = 64              
```

## Compute
Everything can run on single Nvidia 2080Ti with 12GB vram


## Model links

[HF Link](https://huggingface.co/AKRonHF/A3_ANLP)

[T5-base Finetuned](https://1drv.ms/f/c/828b7a34071fe397/IgCPy6xaW6iIS5r7_RNQ1KGRATDV-Kxjwjv1vnkNed_fmrM?e=HU28Fa)

[Llama-1B Finetuned](https://1drv.ms/f/c/828b7a34071fe397/IgAPhk6ikPQYQKBFKNnQCvUCAcudDOriKIz34RhS3prPngo?e=lzlT00)

[MOE_Hash_LBon](https://1drv.ms/f/c/828b7a34071fe397/IgAVIIrSsnjzT55qx--TMZUYAUL1oaotsdOyIFqITLBeErs?e=T7eTXE)

[MOE_TopK_LBon](https://1drv.ms/f/c/828b7a34071fe397/IgCJbqPkFvHfSIm5ReEjETOPASWB3alkutLHNOIwGG5GbHY?e=uU06zc)


