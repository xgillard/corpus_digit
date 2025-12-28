docker run --rm -it \
  -v $(pwd)/xaviergillard:/data \
  --entrypoint /app/llama-quantize \
  local/llama.cpp:full-cuda \
  /data/digita/model-f16.gguf /data/digita/model-q4_k_m.gguf q4_k_m
