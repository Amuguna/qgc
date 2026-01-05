batch_size=2
question_mask_ratio=0.5
distillation_temp=1.0
compressor_hidden_size=4096
num_compressor_layers=4
num_compressor_encoder_layers=2
pool_window_size=4
cand_pool_window_sizes=(4 8 16)
min_num_documents=1 # PwC provides one context per QA
max_num_documents=1
compressor_path=meta-llama/Llama-3.1-8B-Instruct # used to initialize compressor parameters
attn_impl=flash_attention_2 # auto|flash_attention_2|eager|sdpa

# target LLM selector: llama | qwen
target_lm="llama"
case "$target_lm" in
    "llama")
        lm_model_name=llama
        lm_model_hidden_size=4096
        lm_model_path=meta-llama/Llama-3.1-8B-Instruct
        num_attention_heads=32
        ;;
    "qwen")
        lm_model_name=qwen
        lm_model_hidden_size=3584
        lm_model_path=Qwen/Qwen2.5-7B-Instruct
        num_attention_heads=28
        ;;
    *) echo "Unknown target_lm: $target_lm"; exit 1;;
esac

data_path=/ext_hdd/jyjang/dpc/dataset/PwC/PwC_train.jsonl
max_steps=20000
dev_steps=500
test_steps=500
save_steps=1000
logging_steps=100
benchmark_dev_steps=1000
benchmark_test_steps=1000

instruction_name=base # 'base' for NQ, 'short' for TQA and HQA
benchmark_metric=accuracy # NQ: accuracy; TQA: em; HQA: f1

output_dir=/path-to-save
mkdir -p ${output_dir}

accelerate launch --config_file config/bf16.yaml \
    src/train.py \
    --data_path $data_path \
    --compressor_path $compressor_path \
    --lm_model_name $lm_model_name \
    --lm_model_path $lm_model_path \
    --output_dir $output_dir \
    --question_mask_ratio $question_mask_ratio \
    --instruction_name $instruction_name \
    --compressor_hidden_size $compressor_hidden_size \
    --num_attention_heads $num_attention_heads \
    --lm_model_hidden_size $lm_model_hidden_size \
    --num_compressor_layers $num_compressor_layers \
    --num_compressor_encoder_layers $num_compressor_encoder_layers \
    --random_num_documents \
    --max_num_documents $max_num_documents \
    --min_num_documents $min_num_documents \
    --pool_window_size $pool_window_size \
    --train_batch_size $batch_size \
    --eval_batch_size $batch_size \
    --max_steps $max_steps \
    --dev_steps $dev_steps \
    --test_steps $test_steps \
    --save_steps $save_steps \
    --logging_steps $logging_steps \
    --do_benchmark \
    --benchmark_dev_steps $benchmark_dev_steps \
    --benchmark_test_steps $benchmark_test_steps \
    --benchmark_metric $benchmark_metric \
    --gold_first_for_kd \
    --random_pool_window_size \
    --attn_implementation $attn_impl \
    --cand_pool_window_sizes ${cand_pool_window_sizes[@]} \
    | tee ${output_dir}/train.log