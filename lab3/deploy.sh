#!/usr/bin/env bash
# Build the image, push it to Azure Container Registry and run it on Azure Container Apps.
# Needs Docker and `az login`. Safe to run again: it then deploys a new image version.
#   ./deploy.sh            REGION=northeurope ./deploy.sh
set -euo pipefail
cd "$(dirname "$0")/.."          # the repository root is the build context

REGION=${REGION:-polandcentral}
GROUP=${GROUP:-mlops-hw3}        # everything lives in this resource group; destroy.sh deletes it
APP=${APP:-cifar-classifier}
DOCKER=${DOCKER:-docker}
MAX_REPLICAS=${MAX_REPLICAS:-5}  # upper bound for scaling out, and so for the cost

subscription=$(az account show --query id -o tsv)
# registry names are global: derive a stable, anonymous one from the subscription
REGISTRY=${REGISTRY:-mlopshw3$(printf %s "$subscription" | sha256sum | cut -c1-10)}
image="$REGISTRY.azurecr.io/$APP:$(date -u +%Y%m%d%H%M%S)"

echo "== build and push $image"
$DOCKER build --platform linux/amd64 -f lab3/Dockerfile -t "$image" .

for provider in Microsoft.App Microsoft.ContainerRegistry Microsoft.OperationalInsights; do
  az provider register --namespace "$provider" --wait
done
az group create --name "$GROUP" --location "$REGION" --output none

# Takes a few minutes, so Azure works on it while the image is being pushed (--no-wait).
# Not a background `az` process: parallel az commands can corrupt each other's login cache.
env_state() { az containerapp env show -g "$GROUP" -n "$APP-env" --query properties.provisioningState -o tsv 2>/dev/null || true; }
if [ -z "$(env_state)" ]; then
  az monitor log-analytics workspace create -g "$GROUP" -n "$APP-logs" --location "$REGION" --output none
  az containerapp env create -g "$GROUP" -n "$APP-env" --location "$REGION" --no-wait --output none \
    --logs-destination log-analytics \
    --logs-workspace-id "$(az monitor log-analytics workspace show -g "$GROUP" -n "$APP-logs" --query customerId -o tsv)" \
    --logs-workspace-key "$(az monitor log-analytics workspace get-shared-keys -g "$GROUP" -n "$APP-logs" --query primarySharedKey -o tsv)"
fi

az acr create --resource-group "$GROUP" --name "$REGISTRY" --sku Basic --output none
az acr login --name "$REGISTRY" --expose-token --query accessToken --output tsv 2>/dev/null |
  $DOCKER login "$REGISTRY.azurecr.io" --username 00000000-0000-0000-0000-000000000000 --password-stdin
$DOCKER push "$image"

until [ "$(env_state)" = Succeeded ]; do
  case "$(env_state)" in Failed | Canceled) echo "creating the environment failed" >&2; exit 1 ;; esac
  sleep 5
done

echo "== deploy"
if az containerapp show -g "$GROUP" -n "$APP" --output none 2>/dev/null; then
  az containerapp update -g "$GROUP" -n "$APP" --image "$image" --output none
else
  # the app pulls its image with its own managed identity, so there is no registry password anywhere
  az containerapp create -g "$GROUP" -n "$APP" --environment "$APP-env" --image "$image" \
    --registry-server "$REGISTRY.azurecr.io" --registry-identity system \
    --ingress external --target-port 8080 --cpu 0.5 --memory 1Gi \
    --min-replicas 0 --max-replicas "$MAX_REPLICAS" \
    --scale-rule-name http --scale-rule-type http --scale-rule-http-concurrency 10 --output none
fi
url="https://$(az containerapp show -g "$GROUP" -n "$APP" --query properties.configuration.ingress.fqdn -o tsv)"
# a new app can leave its first requests hanging, so do not hand out the URL before it answers
for _ in $(seq 30); do
  if curl -sf --max-time 5 --output /dev/null "$url/healthz"; then echo "URL: $url"; exit 0; fi
  sleep 2
done
echo "deployed, but $url/healthz does not answer" >&2
exit 1
