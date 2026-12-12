# models/

The AI model's weights live here, inside the project folder: `models/ollama/` is the model
store of the project's own model server (Ollama's `OLLAMA_MODELS`), with `manifests/` and
`blobs/`. Qwen3 8B Q4 is about 5 GB.

Git does not hold it (GitHub refuses files over 100 MB). Double-click `Setup.cmd` in the
project folder once to fill it: it copies the model from an Ollama already on the PC,
from a USB stick (`Setup.cmd --from E:\PlantAI`) or downloads it. See `setup/README.md`.
