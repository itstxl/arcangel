# syntax=docker/dockerfile:1
# The PPA's signing key and the CA certificates, for the stages below: the serving image gets neither curl nor its libraries.
FROM ubuntu:24.04 AS fetch

RUN --mount=type=cache,id=arcangel-noble-apt-cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,id=arcangel-noble-apt-lists,target=/var/lib/apt/lists,sharing=locked \
    rm -f /etc/apt/apt.conf.d/docker-clean \
    && apt-get -o Acquire::Retries=5 update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && curl -fsSL --retry 3 'https://keyserver.ubuntu.com/pks/lookup?op=get&search=0x0C0E6AF955CE463C03FC51574D098D70AFBE5E1F' > /intel-graphics.asc

FROM ubuntu:24.04 AS runtime-base

ARG TARGETARCH

RUN test "$TARGETARCH" = amd64 || { echo 'ArcAngel requires linux/amd64' >&2; exit 1; }
# Keep downloaded .debs in BuildKit's cache instead of letting the base image purge them.
# Upgrade first: the base image lags behind Ubuntu's security updates.
# Require fresh PPA indexes so APT cannot silently install Noble's pre-Battlemage toolchain.
RUN --mount=type=cache,id=arcangel-noble-apt-cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,id=arcangel-noble-apt-lists,target=/var/lib/apt/lists,sharing=locked \
    --mount=type=bind,from=fetch,source=/etc/ssl/certs/ca-certificates.crt,target=/tmp/ca.crt \
    --mount=type=bind,from=fetch,source=/intel-graphics.asc,target=/tmp/intel-graphics.asc \
    rm -f /etc/apt/apt.conf.d/docker-clean \
    && echo 'Acquire::Retries "5";' > /etc/apt/apt.conf.d/80-retries \
    && mkdir -p /etc/apt/keyrings \
    && cp /tmp/intel-graphics.asc /etc/apt/keyrings/intel-graphics.asc \
    && echo 'deb [signed-by=/etc/apt/keyrings/intel-graphics.asc,0C0E6AF955CE463C03FC51574D098D70AFBE5E1F] https://ppa.launchpadcontent.net/kobuk-team/intel-graphics/ubuntu noble main' > /etc/apt/sources.list.d/intel-graphics.list \
    && apt-get --error-on=any -o Acquire::Retries=3 -o Acquire::https::CaInfo=/tmp/ca.crt update \
    && apt-get upgrade -y --no-install-recommends -o Acquire::https::CaInfo=/tmp/ca.crt \
    && apt-get install -y --no-install-recommends -o Acquire::https::CaInfo=/tmp/ca.crt libhwloc15 libze-intel-gpu1 libze1 python3

# What only the build stages need
FROM runtime-base AS build-base

RUN --mount=type=cache,id=arcangel-noble-apt-cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,id=arcangel-noble-apt-lists,target=/var/lib/apt/lists,sharing=locked \
    --mount=type=bind,from=fetch,source=/etc/ssl/certs/ca-certificates.crt,target=/tmp/ca.crt \
    apt-get -o Acquire::https::CaInfo=/tmp/ca.crt update \
    && apt-get install -y --no-install-recommends -o Acquire::https::CaInfo=/tmp/ca.crt ca-certificates curl

FROM build-base AS python-env

RUN --mount=type=cache,id=arcangel-noble-apt-cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,id=arcangel-noble-apt-lists,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends python3-pip python3-venv
# The environment itself has no pip: Ubuntu's installs into it, only the wheels whose checksums are listed.
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=bind,source=server/requirements-image.txt,target=/tmp/requirements.txt \
    python3 -m venv --without-pip /opt/venv \
    && python3 -m pip --python /opt/venv/bin/python install --disable-pip-version-check \
        --only-binary=:all: --no-deps --require-hashes -r /tmp/requirements.txt

FROM build-base AS build

# The 2026.2.0-863 compiler runtime package omits the Level Zero adapters.
ARG ONEAPI_VERSION=2026.1.1-325
# oneMKL's SYCL BLAS: the prompt path's matrix multiplies (~2.5x faster prompt reading)
ARG ONEMKL_VERSION=2026.1.0-236
RUN --mount=type=cache,id=arcangel-noble-apt-cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,id=arcangel-noble-apt-lists,target=/var/lib/apt/lists,sharing=locked \
    curl -fsSL --retry 3 https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB > /etc/apt/keyrings/intel-oneapi.asc \
    && echo 'deb [signed-by=/etc/apt/keyrings/intel-oneapi.asc,E9BF0AFC46D6E8B7DA5882F1BAC6F0C353D04109] https://apt.repos.intel.com/oneapi all main' > /etc/apt/sources.list.d/intel-oneapi.list \
    && apt-get --error-on=any -o Acquire::Retries=3 update \
    && apt-get install -y --no-install-recommends \
        "intel-oneapi-compiler-dpcpp-cpp-runtime-2026.1=$ONEAPI_VERSION" \
        "intel-oneapi-compiler-dpcpp-cpp-2026.1=$ONEAPI_VERSION" \
        "intel-oneapi-mkl-sycl-devel-2026.1=$ONEMKL_VERSION" \
        build-essential cmake intel-ocloc ninja-build

# Ship the oneAPI runtime libraries with both Level Zero adapters, without the compiler.
# Dereference Intel's symlinks so the copied libraries stand alone.
RUN set -eu; \
    compiler=/opt/intel/oneapi/compiler/latest/lib; \
    mkdir -p /runtime/lib /runtime/licenses; \
    for lib in libsvml.so libirng.so libimf.so libintlc.so.5 libsycl.so.9 libur_loader.so.0 \
        libur_adapter_level_zero.so.0 libur_adapter_level_zero_v2.so.0; do \
        cp -L "$compiler/$lib" "/runtime/lib/$lib"; \
    done; \
    cp -L /opt/intel/oneapi/umf/latest/lib/libumf.so.1 /runtime/lib/; \
    cp -a /opt/intel/oneapi/licensing /runtime/licenses/oneapi

COPY server/chat_template.sha256 server/tokenizer.sha256 /assets/
WORKDIR /assets
# Both assets come from the same Hugging Face revision. The GGUF is mounted at runtime.
RUN base=https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/c9d028302cd0f035fdf8e7e91f089a4ce94d2195 \
    && curl -fsSL --retry 3 "$base/tokenizer.json" > tokenizer.json \
    && curl -fsSL --retry 3 "$base/chat_template.jinja" > chat_template.jinja \
    && printf '%s  %s\n' "$(cat tokenizer.sha256)" tokenizer.json "$(cat chat_template.sha256)" chat_template.jinja | sha256sum -c

WORKDIR /src

# bmg_g31 is required for Arc Pro B70; the other profiles use bmg_g21.
ARG INK_AOT_TARGETS=bmg_g21
# GPU code modules compiled at once when linking, a few GB of RAM each (empty: the builder's CPUs, at most 8; 1: one at
# a time). Lower it, or cap the builder's memory, on machines with little RAM.
ARG INK_LINK_JOBS=
RUN --mount=type=bind,source=CMakeLists.txt,target=/src/CMakeLists.txt \
    --mount=type=bind,source=src,target=/src/src \
    --mount=type=bind,source=tools,target=/src/tools \
    --mount=type=bind,source=tests,target=/src/tests \
    cmake -S . -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_COMPILER=/opt/intel/oneapi/compiler/2026.1/bin/icpx \
        -DINK_AOT_TARGETS="$INK_AOT_TARGETS" -DINK_MKL=ON ${INK_LINK_JOBS:+-DINK_LINK_JOBS="$INK_LINK_JOBS"} \
    && cmake --build /build --target inkling \
    && mkdir -p /onemkl \
    && cp -L /opt/intel/oneapi/mkl/2026.1/lib/libmkl_sycl_blas.so.6 /opt/intel/oneapi/mkl/2026.1/lib/libmkl_core.so.3 \
        /opt/intel/oneapi/mkl/2026.1/lib/libmkl_intel_ilp64.so.3 /opt/intel/oneapi/mkl/2026.1/lib/libmkl_sequential.so.3 /onemkl/

FROM build AS diagnostics-build

RUN --mount=type=bind,source=CMakeLists.txt,target=/src/CMakeLists.txt \
    --mount=type=bind,source=src,target=/src/src \
    --mount=type=bind,source=tools,target=/src/tools \
    --mount=type=bind,source=tests,target=/src/tests \
    cmake --build /build --target ink-probe bench-decode bench-prefill

FROM runtime-base AS serving

WORKDIR /opt/arcangel
COPY --link --from=build /runtime/ ./
COPY --link --from=python-env /opt/venv /opt/venv
COPY --link --from=build /build/libinkling.so build/libinkling.so
# the four oneMKL libraries libinkling.so loads (176 MB; the runtime packages would add ~750 MB)
COPY --link --from=build /onemkl/ /opt/intel/oneapi/mkl/2026.1/lib/
COPY <<EOF /etc/ld.so.conf.d/onemkl.conf
/opt/intel/oneapi/mkl/2026.1/lib
EOF
COPY --link --from=build /assets/tokenizer.json /assets/chat_template.jinja /assets/chat_template.sha256 server/
COPY server/inkling_server.py server/images.py server/
COPY profiles/nano-q4.routes profiles/

# No setuid / setgid programs (su, mount, passwd, ...): nothing here needs them, and plain `docker run` leaves them usable.
RUN echo /opt/arcangel/lib > /etc/ld.so.conf.d/oneapi.conf && ldconfig \
    && find / -xdev -type f -perm /6000 -exec chmod a-s {} +
ENV PYTHONDONTWRITEBYTECODE=1
USER 10001:10001

# SYCL loads Level Zero adapters on demand, so loading the engine alone won't catch a missing adapter.
RUN ["/opt/venv/bin/python", "-c", "import ctypes; ctypes.CDLL('build/libinkling.so'); ctypes.CDLL('libur_adapter_level_zero.so.0'); ctypes.CDLL('libur_adapter_level_zero_v2.so.0'); ctypes.CDLL('libze_loader.so.1'); ctypes.CDLL('libze_intel_gpu.so.1')"]
# The server's imports, without the packages --no-deps left out.
RUN ["/opt/venv/bin/python", "-c", "import sys; sys.path.insert(0, 'server'); import inkling_server, images, PIL.Image, tokenizers"]

EXPOSE 8082
ENTRYPOINT ["/opt/venv/bin/python", "-u", "server/inkling_server.py", "--host", "0.0.0.0"]
CMD ["--help"]

FROM serving AS diagnostics

COPY --link --from=diagnostics-build /build/ink-probe /build/bench-decode /build/bench-prefill build/

FROM serving AS runtime
