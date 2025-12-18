import os
from huggingface_hub import HfApi

USERNAME = "ErkaMarka"

MODEL_FOLDERS = [
    "mongolian-qwen-3b-finetuned",
    "mongolian-mistral-finetuned",
    "mongolian-gemma2-finetuned",
    "mongolian-chatglm3-finetuned",
]

api = HfApi()

def prepare_inference_folder(src):
    dst = f"{src}-inference"
    os.makedirs(dst, exist_ok=True)

    for fname in os.listdir(src):
        # Skip training junk
        if fname.startswith("checkpoint-"):
            continue
        if fname.endswith((".pt",)) and "optimizer" in fname:
            continue

        # Only copy useful inference files
        if fname.endswith((
            ".json",
            ".txt",
            ".model",
            ".jinja",
            ".safetensors",
            ".bin"
        )):
            src_path = os.path.join(src, fname)
            dst_path = os.path.join(dst, fname)
            if os.path.isfile(src_path):
                os.system(f"cp '{src_path}' '{dst_path}'")

    return dst

for folder in MODEL_FOLDERS:
    if not os.path.isdir(folder):
        print(f"⚠️ Skipping missing folder: {folder}")
        continue

    clean_folder = prepare_inference_folder(folder)
    repo_id = f"{USERNAME}/{clean_folder}"

    print(f"\n🚀 Uploading {repo_id}")

    api.create_repo(
        repo_id=repo_id,
        repo_type="model",
        private=True,
        exist_ok=True
    )

    api.upload_folder(
        folder_path=clean_folder,
        repo_id=repo_id,
        repo_type="model"
    )

    print(f"✅ Done: https://huggingface.co/{repo_id}")

print("\n🎉 All models uploaded (private, inference-only)")

