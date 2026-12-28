# LPSNav (ICRA 2023): legible and predictable robot navigation, 2D simulator, CPU only.
#
# Build:  docker build -t osrr/jlbas__lpsnav:demo .
# Demo (about 1 minute, 90 short simulations, all six policies):
#   docker run --rm --init --network none osrr/jlbas__lpsnav:demo
# Full evaluation of section 4.4 of the thesis (resumable, results in ./out):
#   mkdir -p out && docker run --rm --init --network none --user "$(id -u):$(id -g)" \
#     -v "$PWD/out:/out" osrr/jlbas__lpsnav:demo python /app/docker/run_eval.py --out /out
#   docker run --rm --network none --user "$(id -u):$(id -g)" -v "$PWD/out:/out" \
#     osrr/jlbas__lpsnav:demo python /app/docker/analyse.py /out
# Table 4.1 of the thesis with the authors' own sim.py and eval.py (3 to 5 minutes):
#   docker run --rm --init --network none osrr/jlbas__lpsnav:demo python sim.py -c /app/docker/thesis_table41.toml
# On a host whose default Docker runtime is nvidia add: -e NVIDIA_VISIBLE_DEVICES=void
FROM python:3.10.18-slim-bookworm AS rvo2
RUN apt-get update \
 && apt-get install -y --no-install-recommends g++ make cmake curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "setuptools==65.7.0" "wheel==0.38.4" "Cython==0.29.36"
# The submodule lpsnav/policies/Python-RVO2, at the commit recorded by the repository
ARG RVO2_COMMIT=c2c46ba8d59556aa10faf03479293236efea154d
RUN mkdir /rvo2 \
 && curl -fsSL --retry 5 "https://codeload.github.com/sybrenstuvel/Python-RVO2/tar.gz/${RVO2_COMMIT}" \
    | tar xz -C /rvo2 --strip-components=1
WORKDIR /rvo2
RUN python setup.py build && python setup.py bdist_wheel -d /wheels
# Licences of the third-party parts: Python-RVO2 (Apache 2.0), and gym-collision-avoidance (MIT),
# which has the same CADRL and GA3C-CADRL weight files
ARG GCA_COMMIT=903564097509e3fbdbbb850a3a89729a28377b81
RUN mkdir /licenses && cp LICENSE /licenses/Python-RVO2.txt \
 && curl -fsSL --retry 5 -o /licenses/gym-collision-avoidance.txt \
    "https://raw.githubusercontent.com/mit-acl/gym-collision-avoidance/${GCA_COMMIT}/LICENSE"

FROM python:3.10.18-slim-bookworm
COPY --from=rvo2 /wheels /wheels
# Versions of December 2022, when the code was released
RUN pip install --no-cache-dir "numpy==1.23.5" "scipy==1.9.3" "pandas==1.5.2" "matplotlib==3.6.2" \
      "seaborn==0.12.1" "sympy==1.11.1" "tabulate==0.9.0" "tomli==2.0.1" "tqdm==4.64.1" \
      "tensorflow-cpu==2.11.0" /wheels/*.whl \
 && rm -rf /wheels
ENV MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
COPY --from=rvo2 /licenses /app/licenses
COPY LICENSE /app/licenses/LPSNav.txt
COPY lpsnav /app/lpsnav
COPY docker /app/docker
# The simulator uses paths relative to its package folder
WORKDIR /app/lpsnav
RUN useradd --create-home demo
USER demo
CMD ["python", "/app/docker/run_demo.py"]
