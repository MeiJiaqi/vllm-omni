"""Offline OpenAI CLIP. Report unscaled text/image cosine, ignoring only declared warmups."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CHECKSUMS = {
    "ViT-B/32": "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af",
    "ViT-B/16": "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f",
}


def read_jsonl(path):
    return [
        json.loads(s)
        for s in path.read_text(encoding="utf-8").splitlines()
        if s.strip()
    ]


def pairs(path, samples):
    ids = [r["id"] for r in samples]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate sample IDs")
    if not ids or any(not i.replace("-", "").replace("_", "").isalnum() for i in ids):
        raise ValueError("need nonempty samples and simple IDs")
    records = path / "requests.jsonl"
    if records.exists():
        items = [r for r in read_jsonl(records) if not r.get("warmup", False)]
        by_id = {r["id"]: r for r in items}
        if len(items) != len(ids) or by_id.keys() != set(ids):
            raise ValueError("missing or duplicate generation results")
        for r in samples:
            got = by_id[r["id"]]
            if any(got[k] != r[k] for k in ("text", "seed")):
                raise ValueError(f"prompt/seed mismatch for {r['id']}")
    else:
        by_id = {r["id"]: r for r in samples}
    folder = (
        path / "full"
        if (path / "full").is_dir()
        else path / "inputs"
        if (path / "inputs").is_dir()
        else path
    )
    result = [(by_id[i], folder / (i + ".png")) for i in ids]
    for _, image in result:
        if not image.is_file():
            raise ValueError(f"missing image {image}")
    return result


def summary(cases):
    if not cases or not all(math.isfinite(c["score"]) for c in cases):
        raise ValueError("all samples must have finite scores")
    mean = statistics.mean(c["score"] for c in cases)
    return {
        "mean": mean,
        "cases": cases,
    }


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(args):
    import clip
    import torch
    from PIL import Image
    from PIL import __version__ as pillow

    samples = read_jsonl(args.prompts)
    datasets = [(root, pairs(root, samples)) for root in args.images]
    torch.set_num_threads(args.threads)
    checkpoint = args.cache / (args.model.replace("/", "-") + ".pt")
    sha256 = file_sha(checkpoint)
    if sha256 != CHECKSUMS[args.model]:
        raise ValueError("Unexpected checkpoint SHA-256")
    model, transform = clip.load(str(checkpoint), device="cpu", jit=False)
    model.eval()
    captions = [s["text"] for s in samples]
    lengths = [2 + len(clip.clip._tokenizer.encode(t)) for t in captions]
    if max(lengths) > 77:
        print(
            "Warning: truncating long CLIP text inputs to 77 tokens. See individual token counts."
        )
    with torch.inference_mode():
        texts = model.encode_text(clip.tokenize(captions, truncate=True)).float()
        texts = torch.nn.functional.normalize(texts, dim=-1)
        reference = []
        for index, (path, batch) in enumerate(datasets):
            cases = []
            for i, (sample, f) in enumerate(batch):
                with Image.open(f) as source:
                    image = source.convert("RGB")
                    if image.size == (224, 224):
                        expected = sample.get("clip_input_sha256")
                    else:
                        expected = sample.get("rgb_sha256")
                    if (
                        expected
                        and hashlib.sha256(image.tobytes()).hexdigest() != expected
                    ):
                        raise ValueError(f"RGB hash mismatch {f}")
                    vec = model.encode_image(transform(image).unsqueeze(0)).float()
                vec = torch.nn.functional.normalize(vec, dim=-1)[0]
                score = (vec * texts[i]).sum().item()
                if index == 0:
                    reference.append(vec)
                cases.append(
                    dict(
                        id=sample["id"],
                        score=score,
                        tokens_with_special=lengths[i],
                        truncated=lengths[i] > 77,
                        seed=sample.get("seed"),
                        full_http_seconds=sample.get("full_http_seconds"),
                    )
                )
                if len(datasets) > 1:
                    cases[-1]["image_cosine_to_reference"] = (
                        (vec * reference[i]).sum().item()
                    )
            report = summary(cases)
            report.update(
                model=args.model,
                weight_sha256=sha256,
                torch=torch.__version__,
                pillow=pillow,
                official_evaluation=False,
                metric="cosine (FP32, no prompt prefix, no clamp or multiplier)",
                prompts_sha256=file_sha(args.prompts),
            )
            if (path / "requests.jsonl").exists():
                report["requests_sha256"] = file_sha(path / "requests.jsonl")
            if len(datasets) > 1:
                report["image_reference"] = datasets[0][0].resolve().name
                report["mean_image_cosine_to_reference"] = statistics.mean(
                    c["image_cosine_to_reference"] for c in cases
                )
            if all(c["full_http_seconds"] is not None for c in cases):
                report["mean_http_seconds"] = statistics.mean(
                    c["full_http_seconds"] for c in cases
                )
            output = path / ("scores-" + args.model.replace("/", "-") + ".json")
            output.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(
                path.name,
                args.model,
                len(cases),
                f"mean={report['mean']:.6f}",
                report.get("mean_http_seconds", ""),
            )
            for case in cases:
                print(case["id"], round(case["score"], 6))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "images", nargs="+", type=Path, help="PNG directory or recorded client run(s)"
    )
    cli.add_argument("--prompts", type=Path, default=ROOT / "prompts.jsonl")
    cli.add_argument("--cache", type=Path, default=Path.home() / ".cache/clip")
    cli.add_argument("--model", choices=list(CHECKSUMS), default="ViT-B/32")
    cli.add_argument("--threads", type=int, default=4)
    run(cli.parse_args())
