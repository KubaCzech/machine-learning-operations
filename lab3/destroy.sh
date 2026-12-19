#!/usr/bin/env bash
# Delete everything deploy.sh created, by deleting the resource group. Asks for confirmation.
set -euo pipefail
az group delete --name "${GROUP:-mlops-hw3}"
