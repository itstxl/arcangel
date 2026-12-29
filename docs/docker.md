# Docker

The container route needs nothing on the host but Docker (with the Compose plugin), an x86-64 Linux kernel
6.12+ with the `xe` driver and GPU firmware, and an Intel Xe2 GPU. The image includes the GPU runtime and the
checksum-verified tokenizer and chat template; the model is mounted from your disk.

**The published image.** `ghcr.io/itstxl/arcangel` is this Dockerfile built from `main` by GitHub Actions
([release-image.yml](../.github/workflows/release-image.yml)) for every chip in `cards.tsv` (B570, B580, Pro B50,
Pro B60, Pro B70 and the Lunar Lake 130V / 140V), with a build-provenance attestation:
`gh attestation verify oci://ghcr.io/itstxl/arcangel:latest --repo itstxl/arcangel` checks that it was built by
that workflow from this repository.

**With the installer:** `./install.sh --docker` (or answer "Docker" when it asks) downloads the model, creates
`.env` with `make .env` and fills in your card's recipe, pulls the published image (tagged `arcangel`, the name
compose.yaml runs), and sets up the `arcangel` service to run `docker compose up`. If the pull fails it builds the
image here instead; `--build-image` always builds it from your checkout (for a modified engine). For full-VRAM recipes it also puts the DFlash2 draft model next to the model (in the
folder mounted at `/models`) and turns speculative decoding on. An existing `.env` is backed up and only its
recipe keys (`MODELS_DIR`, `MODEL`, `N_CTX`, `KV_BITS`, `INK_OFFLOAD`, `INK_AOT_TARGETS`, `ARCANGEL_SPEC`,
`ARCANGEL_DFLASH2`) are changed.

**By hand:**

1. Create `.env` with your user ID, group ID and render device's group ID:

   ```
   make .env
   ```

   On a multi-GPU host, find your Arc card's render device in `/dev/dri/by-path/` and pass it:
   `make .env RENDER_NODE=/dev/dri/renderD129`. If `.env` already exists, `make` leaves it alone: edit it
   directly. (A `compose.env` from an older checkout can be renamed to `.env`.)

2. Set your card's recipe from [cards.tsv](../cards.tsv) in `.env`. The defaults are the B580 full-VRAM recipe
   with `~/models/Inkling-2-Mini-UD-Q2_K_XL.gguf` and `/dev/dri/renderD128`.
   - `MODEL`: the GGUF's filename, relative to `MODELS_DIR` (download it from
     [the model repository](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) and use a copy you trust)
   - `N_CTX`, `KV_BITS`: the recipe's context and cache precision
   - `INK_OFFLOAD`: for the offload recipes, the layer ranges (the template shows the B60's)
   - `INK_AOT_TARGETS` (only when you build the image): `bmg_g21` by default (B570, B580, Pro B50, Pro B60);
     `bmg_g31` for a Pro B70
   - speculative decoding (full-VRAM recipes): `ARCANGEL_SPEC=copy`, and for the DFlash2 draft model put its
     `config.json` and `model.safetensors` ([incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2))
     in `MODELS_DIR/dflash2` and set `ARCANGEL_DFLASH2=/models/dflash2`

3. Start it, with the published image or one built from your checkout:

   ```
   docker pull ghcr.io/itstxl/arcangel:latest && docker tag ghcr.io/itstxl/arcangel:latest arcangel
   docker compose run --rm --service-ports arcangel            # the published image
   docker compose run --rm --build --service-ports arcangel    # or: build this checkout (needs BuildKit)
   ```

   Compose loads `.env` and starts the server in the foreground, with your models directory
   mounted read-only at `/models`. Once the model has loaded, `curl -fsS http://127.0.0.1:8082/health`
   answers. Keep `HOST` unset (or `127.0.0.1`): the API does not authenticate requests. An exported shell
   variable takes precedence over `.env`.

**What the container may do.** Compose runs it as your user with no capabilities and no way to gain privileges, a
read-only root file system, the models mounted read-only, and one render node. The only writable place is `/tmp`, in
memory (at most 1 GB) and empty after a restart: the tokenizer built from a Qwen4 or Mistral 5 GGUF and the GPU
driver's compiler cache go there. Anything else the server should write (an `ARCANGEL_TRACE` file, say) needs a path
in `/tmp` or a writable volume. With plain `docker run`, pass the same limits:

```
docker run --rm --read-only --tmpfs /tmp:mode=1777,size=1g --cap-drop ALL --security-opt no-new-privileges=true \
  --pids-limit 4096 --ulimit memlock=-1 --user "$(id -u):$(id -g)" \
  --group-add "$(stat -c %g /dev/dri/renderD128)" --device /dev/dri/renderD128 \
  -v ~/models:/models:ro -p 127.0.0.1:8082:8082 \
  ghcr.io/itstxl/arcangel:nightly --model /models/Inkling-2-Mini-UD-Q2_K_XL.gguf --n-ctx 98304 --kv-bits 4
```

The image has no `curl` or `pip`, and no setuid programs. Its Python packages are pinned by checksum in
[server/requirements-image.txt](../server/requirements-image.txt): a change to `server/requirements.txt` goes there too.

**Develop with Compose Watch.** With `.env` set up and Docker Compose, build the checkout and watch for edits:

```fish
docker compose up --build --watch arcangel
```

Edits to image inputs (such as the engine, Python server, or Dockerfile) rebuild the image and recreate the container.
The server reloads the model and loses any conversation state held in memory.
The models directory stays mounted read-only and is not watched.
Stop and rerun the command after changing `.env`, `compose.yaml`, or `.dockerignore`.

**Diagnostics.** The optional `diagnostics` image adds `ink-probe`, `bench-decode` and `bench-prefill`, with
the same Intel runtime as the server:

```
docker build --target diagnostics -t arcangel:diagnostics .
```

Run it with `--entrypoint /opt/arcangel/build/ink-probe`, your render node passed through and the model mounted
as for the server, and the container path of the GGUF after the image name. For a Pro B70, add
`--build-arg INK_AOT_TARGETS=bmg_g31` to the build.

The build links the GPU code with up to 8 `ocloc` processes at once (one per CPU the builder sees), a few GB of RAM
each. On a machine with little RAM, `--build-arg INK_LINK_JOBS=2` (or `INK_LINK_JOBS=2` in `.env` for Compose) runs
fewer; `1` runs one at a time, the slowest.
