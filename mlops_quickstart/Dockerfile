ARG PYTHON_MINOR=3.13
FROM python:${PYTHON_MINOR}-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /app
COPY export/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && pip check
COPY core.py pyfunc_model.py register.py api.py smoke.py /app/
COPY export /app/export
RUN python -c "from core import Ranker; Ranker('export/model')"
CMD ["uvicorn","api:app","--host","0.0.0.0","--port","8000"]
