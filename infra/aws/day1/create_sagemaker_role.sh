#!/usr/bin/env bash
# Personal AWS account only (Learner Lab already has LabRole).
# Creates the IAM role that SageMaker training jobs and endpoints run as. Safe to run again.
#   bash infra/aws/day1/create_sagemaker_role.sh
set -u
ROLE=CryptoSentinelSageMakerRole

if aws iam get-role --role-name "$ROLE" >/dev/null 2>&1; then
  echo "[ok] role $ROLE exists"
else
  aws iam create-role --role-name "$ROLE" --description "CryptoSentinel SageMaker jobs and endpoints" \
    --assume-role-policy-document '{"Version":"2012-10-17","Statement":[{"Effect":"Allow",
      "Principal":{"Service":"sagemaker.amazonaws.com"},"Action":"sts:AssumeRole"}]}' >/dev/null \
    && echo "[ok] role $ROLE created"
fi
for policy in AmazonSageMakerFullAccess AmazonS3FullAccess; do
  aws iam attach-role-policy --role-name "$ROLE" --policy-arn "arn:aws:iam::aws:policy/$policy" \
    && echo "[ok] $policy attached"
done
echo "Wait ~10 seconds before the first training job (new roles take a moment to be usable)."
