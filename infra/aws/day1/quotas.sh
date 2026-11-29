#!/usr/bin/env bash
# Which SageMaker instance types can this account use? New accounts often start at 0.
# Lists every training / endpoint / serverless quota whose value is above 0. Read-only.
#   bash infra/aws/day1/quotas.sh
set -u
REGION="${AWS_REGION:-$(aws configure get region || echo eu-north-1)}"
q() {  # title, filter on the quota name
  echo "== $1 (value > 0) in $REGION"
  aws service-quotas list-service-quotas --service-code sagemaker --region "$REGION" \
    --query "Quotas[?contains(QuotaName, '$2') && Value > \`0\`].[QuotaName, Value]" --output text \
    | sort | sed 's/^/  /'
}
q "Training jobs" "for training job usage"
q "Spot training jobs" "for spot training job usage"
q "Real-time endpoints" "for endpoint usage"
q "Serverless endpoints" "erverless"
echo "Empty section = every instance type is at 0 there: request an increase (see the README)."
