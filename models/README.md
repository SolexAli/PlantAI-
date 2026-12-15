# models/

The AI model's weights live here, inside the project folder: `gpt-oss-20b-MXFP4.gguf`
(OpenAI gpt-oss-20b, 12.1 GB, Apache 2.0), run by `runtime\llama\llama-server.exe`.

Git does not hold it (GitHub refuses files over 100 MB). `Setup.cmd`, or
`python setup\fetch.py`, downloads it from Hugging Face (ggml-org/gpt-oss-20b-GGUF) and checks
its sha256. Another .gguf works too: put it here and set `llm.model_file` in
`PlantChat\config.local.yaml`.
