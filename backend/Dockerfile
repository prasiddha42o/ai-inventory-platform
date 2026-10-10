# One image for the API, the worker and migrations: the API also fits models
# (ad-hoc predictions, explanations), so it needs everything the worker does.
FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 app

WORKDIR /app

# CPU-only torch; the default Linux wheels bundle several GB of CUDA libraries
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# a named volume mounted here takes over this ownership
RUN mkdir /app/model_artifacts && chown app:app /app/model_artifacts
USER app

# Prophet needs a compiled CmdStan, which pip doesn't install. Without it Prophet
# only fails once a model is fit, so fail the build instead.
RUN python -c "import cmdstanpy; cmdstanpy.install_cmdstan(cores=2)" \
    && python -c "from prophet import Prophet; Prophet()"

COPY . .

ENV PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
