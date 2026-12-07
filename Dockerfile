# syntax=docker/dockerfile:1
#
# Reproducible headless rendering image for Texturang.
#
# Reproducibility guarantees:
#   1. Platform pinned to linux/amd64 so CPU SIMD/BLAS/ONNX/llvmpipe codepaths and
#      prebuilt manylinux wheels are identical across Linux, Windows, and macOS hosts.
#   2. Base image pinned to exact Python 3.13.5-slim-bookworm immutable OCI digest.
#   3. Optional Debian Snapshot pinning via --build-arg DEBIAN_SNAPSHOT=<YYYYMMDDTHHMMSSZ>.
#   4. Python direct & transitive dependencies pinned in requirements-lock.txt with
#      PyPI SHA-256 hashes and installed with --require-hashes --no-deps --only-binary=:all:.
#   5. Deterministic single-threaded numerical execution (BLAS/OpenMP), deterministic
#      Python hashing/locale/timezone, deterministic software OpenGL 3.3 Core rendering
#      (Mesa llvmpipe via Xvfb), and deterministic system font set (DejaVu + Liberation).
#
# Build:
#   docker build --platform=linux/amd64 -t texturang-headless .
#
# Optional strict Debian APT snapshot build:
#   docker build --platform=linux/amd64 --build-arg DEBIAN_SNAPSHOT=20250601T000000Z -t texturang-headless .
#
# Headless render example:
#   docker run --rm \
#     -v "$(pwd)/Starter.txproj:/work/Starter.txproj:ro" \
#     -v "$(pwd)/exports:/output" \
#     texturang-headless \
#     --project /work/Starter.txproj \
#     --output-dir /output

FROM --platform=linux/amd64 python:3.13.5-slim-bookworm@sha256:4c2cf9917bd1cbacc5e9b07320025bdb7cdf2df7b0ceaccb55e9dd7e30987419

LABEL org.opencontainers.image.title="Texturang Headless" \
      org.opencontainers.image.description="Reproducible headless procedural texture rendering environment for Texturang" \
      org.opencontainers.image.licenses="MIT"

ARG DEBIAN_SNAPSHOT=""
ARG DEBIAN_FRONTEND=noninteractive

# Deterministic runtime configuration for Python, numerical libraries, OpenGL software rasterizer, and SDL
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONUTF8=1 \
    PYTHONPATH=/app \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    TZ=UTC \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 \
    BLIS_NUM_THREADS=1 \
    LIBGL_ALWAYS_SOFTWARE=1 \
    GALLIUM_DRIVER=llvmpipe \
    LP_NUM_THREADS=1 \
    MESA_GL_VERSION_OVERRIDE=3.3 \
    MESA_GLSL_VERSION_OVERRIDE=330 \
    MESA_SHADER_CACHE_DISABLE=true \
    SDL_VIDEODRIVER=dummy \
    SDL_AUDIODRIVER=dummy \
    PYGAME_HIDE_SUPPORT_PROMPT=1

# Install minimal headless OpenGL (Mesa llvmpipe + Xvfb/GLX), OpenMP runtime, and deterministic font families
RUN set -eux; \
    apt_opts=""; \
    if [ -n "${DEBIAN_SNAPSHOT}" ]; then \
        printf '%s\n' \
            'Types: deb' \
            "URIs: https://snapshot.debian.org/archive/debian/${DEBIAN_SNAPSHOT}" \
            'Suites: bookworm bookworm-updates' \
            'Components: main' \
            'Signed-By: /usr/share/keyrings/debian-archive-keyring.gpg' \
            '' \
            'Types: deb' \
            "URIs: https://snapshot.debian.org/archive/debian-security/${DEBIAN_SNAPSHOT}" \
            'Suites: bookworm-security' \
            'Components: main' \
            'Signed-By: /usr/share/keyrings/debian-archive-keyring.gpg' \
            > /etc/apt/sources.list.d/debian.sources; \
        apt_opts="-o Acquire::Check-Valid-Until=false -o Acquire::Retries=3"; \
    fi; \
    apt-get update ${apt_opts}; \
    apt-get install -y --no-install-recommends ${apt_opts} \
        xvfb \
        xauth \
        libgl1 \
        libglx-mesa0 \
        libgl1-mesa-dri \
        libegl1 \
        libegl-mesa0 \
        libx11-6 \
        libxext6 \
        libgomp1 \
        fontconfig \
        fonts-dejavu-core \
        fonts-dejavu-extra \
        fonts-liberation; \
    fc-cache -f; \
    ldconfig; \
    rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/*

WORKDIR /app

# Install cryptographically verified, prebuilt Python wheels with zero dependency drift
COPY requirements.txt requirements-lock.txt /app/
RUN python -m pip install \
    --no-cache-dir \
    --require-hashes \
    --no-deps \
    --only-binary=:all: \
    -r /app/requirements-lock.txt

# Copy application code and bundled read-only assets
COPY main.py version.txt SelfLogo.png Starter.txproj /app/
COPY texturang /app/texturang
COPY fonts /app/fonts
COPY shaders /app/shaders
COPY tests /app/tests
COPY docker/verify_headless.py /app/docker/verify_headless.py

# Install entrypoint script (normalize line endings in case repo was checked out with CRLF on Windows)
COPY docker/entrypoint.sh /usr/local/bin/texturang-entrypoint
RUN sed -i 's/\r$//' /usr/local/bin/texturang-entrypoint && \
    chmod 0755 /usr/local/bin/texturang-entrypoint

# Create unprivileged runtime user and writable mount/output directories while keeping /app immutable
RUN groupadd --gid 1000 texturang && \
    useradd --uid 1000 --gid 1000 --home-dir /tmp --shell /bin/sh --no-create-home texturang && \
    chmod -R a+rX /app && \
    mkdir -p /app/exports /work /output && \
    chown -R texturang:texturang /app/exports /work /output

USER texturang

# Build-time reproducibility & headless OpenGL/ONNX/font verification
RUN xvfb-run --auto-servernum --server-args="-screen 0 1280x720x24 -ac +extension GLX +render -noreset" \
        python /app/docker/verify_headless.py && \
    rm -rf /tmp/.X*-lock /tmp/.X11-unix/X* /tmp/xvfb-run.* /tmp/.cache /tmp/.ses /tmp/mat-debug-*.log

ENTRYPOINT ["/usr/local/bin/texturang-entrypoint"]
CMD ["--help"]
