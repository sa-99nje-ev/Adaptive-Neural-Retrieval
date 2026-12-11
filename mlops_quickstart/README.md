# NQTables MLOps quickstart

Scope: CPU deployment of the existing 53-feature candidate reranker (V5 HGB + listwise equal z-score fusion). NOT raw-text/full-corpus retrieval, retraining, independent scoring, or Savant serving. No API keys, no test files, no modifications to research artifacts. Export uses trusted original local weights and fixed first 16 dev groups. NumPy/SciPy portable neural forward is validated against CPU PyTorch and original top-10 ranks before any deployment. Exact sklearn and numerical dependency versions are copied from the training environment into the requirements. MLflow 3.18.0 pinned; remaining runtime dependencies resolved during Docker build. A platform incompatibility fails the gate rather than silently changing the model.

## Windows steps

Save ZIP in C:\Projects\ProbabilisticRetrieval and extract there (creates mlops_quickstart). From repository root, with original Python venv:

```powershell
& $py .\mlops_quickstart\export_frozen.py
```

Expected PASS for 16 groups. Preserve any interrupted export.building directory; investigate failures rather than ignoring them. This stage reads only original development assets and may run while holdout ranking is active, but Docker/Kubernetes adds host resource pressure; preferably deploy after holdout finishes.

Prerequisites: running local Linux-container Docker daemon, kubectl, ready single-node local Kubernetes (Docker Desktop context `docker-desktop` or k3d cluster `nqtables-mlops`), default dynamic storage class, pip/container image download access, enough disk and RAM. Check `docker info`, `kubectl config get-contexts`, `kubectl --context <local-context> get nodes`, `kubectl --context <local-context> get storageclass`. If k3d is installed and Docker running but no existing local cluster, explicitly run `k3d cluster create nqtables-mlops --agents 0` (new cluster; do not use an unrelated existing cluster). Docker Desktop Kubernetes must be enabled in its UI. Do not run both.

```powershell
# Choose one verified context, not both.
$ctx = 'docker-desktop'
# $ctx = 'k3d-nqtables-mlops'
& .\mlops_quickstart\Deploy.ps1 -Context $ctx
```

Inspect downloaded code before unblocking the script if Windows blocks it. Script refuses existing namespace, nonlocal Docker daemon and unrecognized Kubernetes endpoints. It builds one image, creates namespace, service accounts, role binding, persistent MLflow registry/tracking server, runs registration Job with gate, launches FastAPI deployment, tests 16 real REST requests, rejects bad schema, and verifies developer impersonation permissions. If Docker Desktop cannot see the image (ErrImageNeverPull), do not blindly change imagePullPolicy: inspect the Kubernetes provisioner/image store. No automatic cleanup or retries. Registry Job registers after all local and packaged parity checks pass. No Argo workflow, actual training, multiuser login, or production security claimed. MLflow and API are unauthenticated ClusterIP services; never expose them publicly. RBAC restricts the example developer Kubernetes identity, not HTTP endpoints. One namespace is not a network security boundary. SQLite/PVC intended for local development only.

After success, inspect MLflow UI and API in separate PowerShell terminals:

```powershell
kubectl --context $ctx -n nqtables-mlops port-forward --address 127.0.0.1 svc/mlflow 5000:5000
kubectl --context $ctx -n nqtables-mlops port-forward --address 127.0.0.1 svc/reranker 8000:8000
```

Open http://127.0.0.1:5000 and http://127.0.0.1:8000/docs. Registry version and actual smoke timing appear in deployment stdout. This is in-cluster serial HTTP latency for precomputed feature rows, not retrieval end-to-end latency. Preserve evidence; no invented performance results. Model selection remains the existing frozen V5 selection. Test results stay untouched.

Synthetic tests: `& $py .\mlops_quickstart\selftest.py`. The author checked synthetic numerical/rank parity and malformed inputs, Python compilation and YAML parsing; no live MLflow or Kubernetes execution in author environment.
