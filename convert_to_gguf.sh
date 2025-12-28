docker run --rm -it \
  -v $(pwd)/xaviergillard:/data \
  --entrypoint python3 \
  local/llama.cpp:full-cuda \
  /app/convert_hf_to_gguf.py /data/digita --outfile /data/digita/model-f16.gguf

