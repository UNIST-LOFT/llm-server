import argparse
import logging
import os
import subprocess

MODELS = {
    'llama-4-scout': 'meta-llama/Llama-4-Scout-17B-16E-Instruct',
    'llama-3-2': 'meta-llama/Llama-3.2-1B-Instruct',
    'qwen-3-next': 'Qwen/Qwen3-Next-80B-A3B-Instruct',
    'qwen-3': 'Qwen/Qwen3-1.7B',
    'qwen-3-coder-next': 'Qwen/Qwen3-Coder-Next',
    'deepseek-v4-flash': 'deepseek-ai/DeepSeek-V4-Flash',
    'qwen-3-coder': 'nvidia/Qwen3-Coder-480B-A35B-Instruct-NVFP4', # quantized
    'glm-4.6': 'bullpoint/GLM-4.6-AWQ', # quantized
    'minimax-m3.1-flash': 'MiniMaxAI/MiniMax-M3.1-Flash',
    'qwen-3.8': 'Qwen/Qwen3.8-27B'
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM Server")
    parser.add_argument('model', type=str, choices=MODELS.keys(),
                        help='The model to serve.')
    parser.add_argument('--gpu-id', nargs='+', type=int, default=None,
                        help='List of GPU IDs to use for model loading.')
    parser.add_argument('--gpu-mem-utilization', type=float, default=0.85,
                        help='GPU memory utilization for model loading. Default: 0.85')
    parser.add_argument('-p', '--port', type=int, default=5000,
                        help='Port to run the server on.')
    parser.add_argument('--log-debug', action='store_true',
                        help='Enable debug level logging.')
    parser.add_argument('--max-tokens', type=int, default=131072,
                        help='Max length of tokens for model (prompt + response). Default: 131072')
    parser.add_argument('--enable-tool', action='store_true',
                        help='Enable the use of external tools. Recommended when using LLMs in agentic.')
    parser.add_argument('-i', '--model-path', type=str, default=None,
                        help='Path to the local model checkpoint. Overrides the default model path if provided.')
    parser.add_argument('--kv-cache-dtype', type=str, default=None,
                        choices=['auto', 'bfloat16', 'fp8', 'fp8_e4m3', 'fp8_e5m2'],
                        help='KV cache dtype. fp8 halves KV memory (more concurrent requests). '
                             'NOTE: "auto" follows the checkpoint, so FP8-KV checkpoints (e.g., qwen-3-coder NVFP4) '
                             'still use fp8; pass bfloat16 to force a bf16 KV cache. '
                             'Default: model-specific (auto for most models).')
    parser.add_argument('--max-num-seqs', type=int, default=64,
                        help='Max number of concurrent sequences in a batch. Default: 64')
    parser.add_argument('--max-num-batched-tokens', type=int, default=None,
                        help='Max tokens per scheduler step (prefill chunk size). Default: vLLM default')
    parser.add_argument('--pp-size', type=int, default=1,
                        help='Pipeline parallel size. Tensor parallel size = number of GPUs / pp-size. Default: 1')
    parser.add_argument('--no-expert-parallel', action='store_true',
                        help='Disable expert parallelism for MoE models.')
    parser.add_argument('--nccl-mode', type=str, default='default',
                        choices=['default', 'p2p-sys', 'shm-memcpy'],
                        help='NCCL transport tuning for GPUs without full P2P (e.g., NVLink pairs over PCIe). '
                             'p2p-sys: force PCIe P2P between all GPUs (NCCL_P2P_LEVEL=SYS). '
                             'shm-memcpy: use copy engines for host shared-memory transfers '
                             '(NCCL_SHM_USE_CUDA_MEMCPY=1). Default: NCCL default.')
    parser.add_argument('--disable-custom-all-reduce', action='store_true',
                        help="Use NCCL instead of vLLM's custom all-reduce kernel. "
                             'Use this if the server crashes in custom_all_reduce.cuh (e.g., in Docker).')
    args = parser.parse_args()
    logger = logging.getLogger(__name__)
    logging.basicConfig(level=logging.DEBUG if args.log_debug else logging.INFO)

    if args.gpu_id is not None:
        logger.info(f"Using GPUs: {args.gpu_id}")
        os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, args.gpu_id))
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID' # Ensure consistent GPU ordering
    # Reduce CUDA memory fragmentation. setdefault keeps a user-provided value.
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    # Flush logs immediately even when piped (e.g., `| tee`), so crash logs are not lost.
    os.environ.setdefault('PYTHONUNBUFFERED', '1')
    if args.log_debug:
        os.environ['VLLM_LOGGING_LEVEL'] = 'DEBUG'
    if args.nccl_mode == 'p2p-sys':
        os.environ['NCCL_P2P_LEVEL'] = 'SYS'
    elif args.nccl_mode == 'shm-memcpy':
        os.environ['NCCL_SHM_USE_CUDA_MEMCPY'] = '1'
    if args.nccl_mode != 'default':
        logger.info(f"NCCL mode: {args.nccl_mode}")

    num_gpus = len(args.gpu_id) if args.gpu_id is not None else 1
    if args.pp_size < 1 or num_gpus % args.pp_size != 0:
        parser.error(f"--pp-size ({args.pp_size}) must divide the number of GPUs ({num_gpus}).")
    tp_size = num_gpus // args.pp_size

    if args.model in ('qwen-3-coder-next', 'deepseek-v4-flash'):
        dtype = 'auto'
    else:
        dtype = 'bfloat16'

    cmd = ['vllm', 'serve']
    if args.model_path is not None:
        cmd += [args.model_path, '--served-model-name', MODELS[args.model]]
    else:
        cmd += [MODELS[args.model]]

    cmd += [
        '--tensor-parallel-size', str(tp_size),
        '--pipeline-parallel-size', str(args.pp_size),
        '--dtype', dtype,
        '--max-model-len', str(args.max_tokens),
        '--gpu-memory-utilization', str(args.gpu_mem_utilization),
        '--host', '0.0.0.0',
        '--port', str(args.port),
        '--max-num-seqs', str(args.max_num_seqs),
        '--trust-remote-code',
        '--enable-prefix-caching',
        '--enable-chunked-prefill',
    ]
    if args.disable_custom_all_reduce:
        cmd += ['--disable-custom-all-reduce']
    if args.max_num_batched_tokens is not None:
        cmd += ['--max-num-batched-tokens', str(args.max_num_batched_tokens)]
    # qwen-3.8 is a dense model: expert parallelism does not apply.
    if not args.no_expert_parallel and args.model != 'qwen-3.8':
        cmd += ['--enable-expert-parallel']
    # qwen-3-coder (NVFP4): quantization is auto-detected from the checkpoint (modelopt_fp4),
    # and the checkpoint ships calibrated FP8 KV scales, so --kv-cache-dtype fp8 is supported.

    kv_cache_dtype = args.kv_cache_dtype
    if kv_cache_dtype is None:
        if args.model == 'deepseek-v4-flash':
            kv_cache_dtype = 'fp8'
        elif args.model == 'minimax-m3.1-flash' and args.enable_tool:
            kv_cache_dtype = 'auto'
    if kv_cache_dtype is not None:
        cmd += ['--kv-cache-dtype', kv_cache_dtype]
    if args.enable_tool:
        cmd += ['--enable-auto-tool-choice']
        if 'qwen' in args.model:
            cmd += ['--tool-call-parser', 'qwen3_coder']
            # Only thinking models: on non-thinking (Instruct/Coder) models the qwen3
            # parser sees no </think> and moves the whole answer into reasoning_content.
            if args.model in ('qwen-3', 'qwen-3.8'):
                cmd += ['--reasoning-parser', 'qwen3']
        if 'glm' in args.model:
            cmd += ['--tool-call-parser', 'glm45', '--reasoning-parser', 'glm45']
        if 'minimax' in args.model:
            cmd += ['--reasoning-parser', 'minimax_m3',
                    '--moe-backend', 'marlin', '--disable-hybrid-kv-cache-manager',
                    '--tool-call-parser', 'minimax_m3']

    logger.info(f"Starting LLM server with command: {' '.join(cmd)}")
    res = subprocess.run(cmd)
    if res.returncode != 0:
        logger.error(f"LLM server exited with code {res.returncode}")
    else:
        logger.info("LLM server exited successfully")