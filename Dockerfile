# syntax=docker/dockerfile:1
# shifter-780m OpenAI-compatible server (pure Vulkan, Mesa RADV).
#
#   docker build -t shifter-780m .
#   docker run --rm -p 8000:8000 --device /dev/dri --group-add "$(getent group render | cut -d: -f3)" \
#     -v "$PWD/models:/app/models" -v shifter-cache:/root/.cache/shifter-780m \
#     shifter-780m --model models/qwen4/Qwen4-35B-A3B-SHI4.gguf \
#                  --engram models/qwen4/Qwen4-35B-A3B-engram-Q8_0.gguf_file
#
# Models are not baked in: mount them under /app/models. Extra arguments go to serve.py.
# Alpine keeps the image small: only the AMD Vulkan driver (RADV) is installed.

FROM alpine:3.25 AS build
RUN apk add --no-cache g++ make vulkan-loader-dev vulkan-headers shaderc python3
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
# huggingface-hub is only used by the download CLI, not by the server.
RUN uv sync --frozen --no-dev --python /usr/bin/python3 --no-python-downloads \
      --no-install-package huggingface-hub --no-install-package hf-xet
COPY Makefile ./
COPY src ./src
COPY third_party ./third_party
RUN make -j"$(nproc)" build/engine build/spv/.stamp && strip build/engine

FROM alpine:3.25
RUN apk add --no-cache mesa-vulkan-ati vulkan-loader python3 libstdc++
WORKDIR /app
COPY --from=build /app/.venv ./.venv
COPY --from=build /app/build/engine ./build/engine
COPY --from=build /app/build/spv ./build/spv
COPY serve.py compaction.py ./
COPY shifter_serve ./shifter_serve
COPY tools ./tools
COPY scripts ./scripts
COPY vocab ./vocab
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1
EXPOSE 8000
VOLUME ["/app/models", "/root/.cache/shifter-780m"]
ENTRYPOINT ["python", "serve.py", "--host", "0.0.0.0"]
