#!/usr/bin/env bash
# End of EVERY AWS session (laptop): stop the instance and delete every hourly-billed SageMaker endpoint.
# Data (S3, DynamoDB) and the instance disk are kept.   bash infra/aws/stop_session.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
source infra/aws/common.sh
IID=$(instance_id)
if [ -n "$IID" ] && [ "$IID" != "None" ]; then
  aws ec2 stop-instances --instance-ids "$IID" >/dev/null && ok "stopping $IID"
fi
for ep in $(aws sagemaker list-endpoints --query 'Endpoints[].EndpointName' --output text); do
  if is_serverless "$ep"; then ok "kept serverless endpoint $ep (billed per request only)"
  else aws sagemaker delete-endpoint --endpoint-name "$ep" && ok "deleted endpoint $ep (billed per hour)"; fi
done
for nb in $(aws sagemaker list-notebook-instances --status-equals InService --query 'NotebookInstances[].NotebookInstanceName' --output text); do
  aws sagemaker stop-notebook-instance --notebook-instance-name "$nb" && ok "stopped notebook $nb"
done
echo "Done. Check with: bash infra/aws/status.sh"
