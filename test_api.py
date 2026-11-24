import requests

LLM_URL = "http://podsos:8083"

models_url = f"{LLM_URL}/models"
response = requests.get(models_url)

data = response.json()
models = data.get("data", [])

print(f"Найдено моделей: {len(models)}")
for model in models:
    print(f" - {model['id']}")
