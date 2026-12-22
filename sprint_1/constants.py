import os

__z_ai_key = os.environ.get("Z_AI_API_KEY", None)
__ali_key = os.environ.get("ALIBABA_API_KEY", None)

creds = {
    "z.ai": {
        "url": "https://api.z.ai/api/coding/paas/v4/",
        "api_key": __z_ai_key,
        "model": "glm-5.3-flash",
    },
    "podsos_mistral": {
        "url": "http://podsos:8081/v1",
        "api_key": "podsos",
        "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
    },
    "podsos_lfm3-1.7b": {
        "url": "http://podsos:8082/v1",
        "api_key": "podsos",
        "model": "lfm3-1.7b",
    },
    "podsos_qwen2.5-1.5b-instruct": {
        "url": "http://podsos:8082/v1",
        "api_key": "podsos",
        "model": "qwen2.5-1.5b-instruct",
    },
    "ali_qwen_flash": {
        "url": "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1",
        "api_key": __ali_key,
        "model": "qwen3.8-flash",
    },
    "ali_deepseek": {
        "url": "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1",
        "api_key": __ali_key,
        "model": "deepseek-v4.1-flash",
    },
}
