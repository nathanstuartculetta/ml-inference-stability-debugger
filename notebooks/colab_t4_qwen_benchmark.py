"""Optional Google Colab Tesla T4 GPU benchmark on an ungated Hugging Face LLM.

Usage in Google Colab (Runtime -> Change runtime type -> T4 GPU):
    !pip -q install transformers accelerate
    !python notebooks/colab_t4_qwen_benchmark.py
"""

import gc
import json
import time
import torch


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not detected. Run this script on a Colab T4 or local NVIDIA GPU.")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = "Qwen/Qwen2.5-0.5B"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16).cuda().eval()
    inputs = tok(
        ["Summarize quarterly SaaS cohort retention trends in 3 bullet points."] * 8,
        return_tensors="pt",
        padding=True,
    ).to("cuda")

    def bench_hf(use_patch: bool, steps: int = 20):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        retained = []
        t0 = time.perf_counter()
        for _ in range(steps):
            if not use_patch:
                out = model(**inputs).logits
                retained.append(out.mean())  # retains autograd graph across steps
                if len(retained) > 4:
                    del retained[0]
            else:
                with torch.inference_mode():
                    out = model(**inputs).logits
                retained.append(float(out.mean().item()))
                if len(retained) > 1:
                    del retained[:-1]
        torch.cuda.synchronize()
        peak_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
        return round(peak_gb, 3), round(time.perf_counter() - t0, 2)

    b_gb, b_s = bench_hf(False)
    p_gb, p_s = bench_hf(True)
    reduction_pct = round((b_gb - p_gb) / b_gb * 100.0, 1)

    report = {
        "gpu": torch.cuda.get_device_name(0),
        "model": model_id,
        "precision": "fp16",
        "baseline_peak_vram_gb": b_gb,
        "baseline_elapsed_sec": b_s,
        "patched_peak_vram_gb": p_gb,
        "patched_elapsed_sec": p_s,
        "vram_reduction_pct": reduction_pct,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
