# One image for the API, the worker and migrations: the API also fits models
# (ad-hoc predictions, explanations), so it needs everything the worker does.
FROM python:3.11-slim

RUN useradd --create-home --uid 10001 app

WORKDIR /app

# CPU-only torch; the default Linux wheels bundle several GB of CUDA libraries
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt \
    && pip uninstall -y nvidia-nccl-cu12  # 400 MB of multi-GPU support xgboost pulls in

# a named volume mounted here takes over this ownership
RUN mkdir /app/model_artifacts && chown app:app /app/model_artifacts
USER app

# Prophet's wheel bundles its Stan backend. If that ever breaks it only shows once
# a model is fit, so fit one here and fail the build instead.
RUN python -c "import pandas as pd; from prophet import Prophet; \
    Prophet().fit(pd.DataFrame({'ds': pd.date_range('2025-01-01', periods=30), 'y': range(30)}))" \
    && python -c "import torch, xgboost, shap"

COPY . .

ENV PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
