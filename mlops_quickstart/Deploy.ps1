param([Parameter(Mandatory=$true)][ValidateSet('docker-desktop','k3d-nqtables-mlops')][string]$Context)
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
Set-Location $here
function Assert-Exit([string]$Step) { if ($LASTEXITCODE -ne 0) { throw "$Step failed; inspect output, preserve state" } }
function K { & kubectl --context $Context @args; Assert-Exit 'kubectl' }
if (!(Test-Path 'export\EXPORT_REPORT.json')) { throw 'Run export_frozen.py first' }
$report = Get-Content 'export\EXPORT_REPORT.json' -Raw | ConvertFrom-Json
if (-not $report.passed -or $report.exact_top10 -ne 16) { throw 'Export gate did not pass' }
$dockerContext = & docker context show; Assert-Exit 'Docker context'
$endpoint = & docker context inspect $dockerContext --format '{{.Endpoints.docker.Host}}'; Assert-Exit 'Docker context inspect'
if ($endpoint -notmatch '^(npipe:|unix:)') { throw 'Only a local Docker daemon is allowed' }
& docker info --format '{{.OSType}}'; Assert-Exit 'Docker info'
$server = K config view --minify -o 'jsonpath={.clusters[0].cluster.server}'
if ($server -notmatch '^https://(127\.0\.0\.1|localhost|0\.0\.0\.0|kubernetes\.docker\.internal)(:[0-9]+)?/?$') { throw "Cluster API is not a recognized local endpoint: $server" }
K get nodes
$ns = K get namespaces -o json | Out-String | ConvertFrom-Json
if ($ns.items.metadata.name -contains 'nqtables-mlops') { throw 'Namespace already exists; preserving it. Inspect status, do not blindly recreate' }
$sc = K get storageclass -o json | Out-String | ConvertFrom-Json
if (-not ($sc.items | Where-Object { $_.metadata.annotations.'storageclass.kubernetes.io/is-default-class' -eq 'true' -or $_.metadata.annotations.'storageclass.beta.kubernetes.io/is-default-class' -eq 'true' })) { throw 'No default storage class; registry needs persistent storage' }
& docker build --build-arg "PYTHON_MINOR=$($report.python_minor)" -t nqtables-mlops:v1 .; Assert-Exit 'Docker build'
if ($Context -eq 'k3d-nqtables-mlops') { & k3d image import nqtables-mlops:v1 -c nqtables-mlops; Assert-Exit 'K3d import' }
K create namespace nqtables-mlops
K apply -f infra.yaml
K -n nqtables-mlops rollout status deployment/mlflow --timeout=300s
K apply -f register.yaml
K -n nqtables-mlops wait --for=condition=complete job/register-v1 --timeout=900s
K -n nqtables-mlops logs job/register-v1
K apply -f serve.yaml
K -n nqtables-mlops rollout status deployment/reranker --timeout=360s
K -n nqtables-mlops exec deployment/reranker -- python smoke.py
$sa='system:serviceaccount:nqtables-mlops:ml-developer'
$allowed = & kubectl --context $Context -n nqtables-mlops auth can-i get pods --as=$sa; Assert-Exit 'RBAC allowed check'
$denied = & kubectl --context $Context -n nqtables-mlops auth can-i get secrets --as=$sa
if (($allowed -join '').Trim() -ne 'yes' -or ($denied -join '').Trim() -ne 'no') { throw 'RBAC check failed' }
$denyDelete = & kubectl --context $Context -n nqtables-mlops auth can-i delete deployments --as=$sa
if (($denyDelete -join '').Trim() -ne 'no') { throw 'RBAC delete-denial check failed' }
K -n nqtables-mlops get deployments,pods,services,pvc,jobs
Write-Output 'LOCAL MLOPS DEPLOYMENT AND REST/RBAC GATES PASSED'
