from huggingface_hub import HfApi

api = HfApi()

repo_id = "ErkaMarka/mongolian-qwen-7b-finetuned"
local_folder = "mongolian-qwen-7b-finetuned"

api.create_repo(
    repo_id=repo_id,
    repo_type="model",
    private=True,
    exist_ok=True
)

api.upload_folder(
    folder_path=local_folder,
    repo_id=repo_id,
    repo_type="model",
)

print("✅ Uploaded to https://huggingface.co/" + repo_id)

