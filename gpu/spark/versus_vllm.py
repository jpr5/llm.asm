#!/usr/bin/env python3
"""versus_vllm.py MODEL GIVEN.json -- vLLM's part of versus.py, run by vLLM's own
Python: times for one request at a time, then for 16 at once.  The last line of
its output is a line of JSON.  No network: the model has to be there."""
import json
import os
import sys
import time

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1")


def main():
    import torch
    import vllm
    model = sys.argv[1]
    with open(sys.argv[2]) as f:
        g = json.load(f)
    llm = vllm.LLM(model=model, max_model_len=g["context"], gpu_memory_utilization=g["memory"], kv_cache_memory_bytes=g["cache"],
                   enable_prefix_caching=False, max_num_seqs=16, seed=0)

    def take(ids, n, many=1):
        t = time.perf_counter()
        out = llm.generate([{"prompt_token_ids": ids}] * many, vllm.SamplingParams(temperature=0, max_tokens=n, ignore_eos=True), use_tqdm=False)
        t = time.perf_counter() - t
        assert len(out) == many and all(len(o.outputs[0].token_ids) == n for o in out)
        return t
    one, whole = {}, {}
    for size, ids in g["prompts"].items():
        one[size] = [take(ids, 1) for _ in range(g["rounds"])][1:]
        whole[size] = [take(ids, g["write"] + 1) for _ in range(g["rounds"])][1:]
    ids = g["prompts"]["512"]
    times = sorted(take(ids, g["write"], 16) for _ in range(3))
    weights = "unquantized"
    try:
        with open(os.path.join(model, "config.json")) as f:
            q = json.load(f).get("quantization_config")
        if q:
            weights = "%s, %s bits" % (q.get("quant_method"), q.get("bits", "?"))
    except OSError:
        weights = "unknown"
    print(json.dumps({"versus": {"one": one, "all": whole, "many": 16 * g["write"] / times[1], "vllm": vllm.__version__,
                                 "torch": torch.__version__, "weights": weights}}), flush=True)


if __name__ == "__main__":
    main()
