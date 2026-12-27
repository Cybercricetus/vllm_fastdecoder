"""One run with vLLM's own defaults: no kv_cache_memory_bytes, no block_size.

The benchmarks set both, so they never exercise what a user gets. The prompts
need more KV than the GPU holds, so part of it must go to the CPU tier.
    FASTDECODE_CPU_KV_GB=16 FASTDECODE_STATS=1 python infra/aws/phase1_defaults.py
"""
from vllm import LLM, SamplingParams


def main() -> None:
    llm = LLM(model="lmsys/vicuna-7b-v1.5", attention_backend="CUSTOM",
              enable_prefix_caching=False, enable_chunked_prefill=False,
              max_model_len=2048, max_num_batched_tokens=4096, max_num_seqs=128)
    filler = "The quick brown fox jumps over the lazy dog. " * 20
    prompts = [f"{filler}\nUSER: Name the capital of France, then write a short "
               f"paragraph about the number {i}. ASSISTANT:" for i in range(128)]
    outs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=256, ignore_eos=True))
    texts = [o.outputs[0].text for o in outs]
    for i in (0, 63, 127):
        print(f"SAMPLE {i}: {texts[i][:200]!r}")
    print(f"DEFAULTS mention Paris: {sum('Paris' in t for t in texts)}/{len(texts)}")


if __name__ == "__main__":
    main()
