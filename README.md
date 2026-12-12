# Talk Like Elon

Fine-tuned Qwen2.5-1.5B-Instruct (LoRA, Unsloth), quantized to GGUF Q4_K_M, served with FastAPI on CPU.

- Model: https://huggingface.co/mennatawfik/qwen2.5-1.5b-elon-gguf
- This is an AI simulation. It is not Elon Musk and can say things he never said.

## Run in GitHub Codespaces
1. Open the repository in a Codespace. `.devcontainer/devcontainer.json` installs `requirements.txt` and pre-downloads the model from Hugging Face.
2. Start the API from the repository root:
   ```
   uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```
   Startup is ready when the log shows "Application startup complete".
3. In the **Ports** tab, right-click port 8000 and set **Port Visibility → Public**.
4. Docs: `<port-8000-url>/docs`

## Example requests
```
curl <API_URL>/health

curl -X POST <API_URL>/chat -H "Content-Type: application/json" \
  -d '{"question":"What do you think about Mars?","max_new_tokens":128,"temperature":0.0,"seed":42}'
```

## User interface
See the note at the top of `ui/index.html`. Set the API address in `ui/config.js`, then:
```
cd ui && python -m http.server 5500
```
