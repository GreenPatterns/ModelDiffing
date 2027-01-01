# CPU environment of the artifact. The container needs no network, no GPU and no special rights.
#   docker build -t signal-evasion .
#   docker run --rm --network none signal-evasion
FROM python:3.10.14-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /artifact

# The packages come first, so that an edit of the code does not install them again.
COPY requirements.txt constraints.txt .
RUN pip install torch==2.4.0+cpu --extra-index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

RUN useradd --create-home reviewer && chown reviewer /artifact
COPY --chown=reviewer . .
USER reviewer

CMD ["python", "scripts/verify.py", "--level", "full"]
