#!/usr/bin/env bash
# Step 6 processing (laptop): the Lambda that turns the live raw files into Parquet.
# (Replaces the Glue job: this account is denied Glue jobs; the Glue Data Catalog still works.)
#   bash infra/aws/setup_lambda.sh             create / update the function
#   bash infra/aws/setup_lambda.sh run         process ALL raw files once (first time)
#   bash infra/aws/setup_lambda.sh run 3       process the last 3 hours
#   bash infra/aws/setup_lambda.sh schedule    run it every hour automatically (EventBridge)
#   bash infra/aws/setup_lambda.sh unschedule
set -uo pipefail
cd "$(dirname "$0")/../.."
source infra/aws/common.sh
FN=cs-live-raw-to-parquet
ROLE=CryptoSentinelLambdaRole
RULE=cs-live-raw-to-parquet-hourly

case "${1:-setup}" in
run)
  if [ -n "${2:-}" ]; then PAYLOAD="{\"hours\": $2}"; else PAYLOAD='{"all": true}'; fi
  echo "invoking $FN with $PAYLOAD ..."
  aws lambda invoke --function-name "$FN" --cli-binary-format raw-in-base64-out --payload "$PAYLOAD" \
    --cli-read-timeout 600 /tmp/cs-lambda-out.json --query 'FunctionError' --output text
  echo; cat /tmp/cs-lambda-out.json; echo
  exit 0 ;;
schedule)
  ARN=$(aws lambda get-function --function-name "$FN" --query Configuration.FunctionArn --output text) || exit 1
  RARN=$(aws events put-rule --name "$RULE" --schedule-expression "rate(1 hour)" --query RuleArn --output text)
  aws lambda add-permission --function-name "$FN" --statement-id events-hourly --action lambda:InvokeFunction \
    --principal events.amazonaws.com --source-arn "$RARN" >/dev/null 2>&1 || true
  aws events put-targets --rule "$RULE" --targets "Id=1,Arn=$ARN,Input={\"hours\":2}" >/dev/null && ok "runs every hour"
  exit 0 ;;
unschedule)
  aws events remove-targets --rule "$RULE" --ids 1 >/dev/null 2>&1
  aws events delete-rule --name "$RULE" && ok "hourly schedule removed"
  exit 0 ;;
esac

echo "== Lambda role"
if ! aws iam get-role --role-name "$ROLE" >/dev/null 2>&1; then
  aws iam create-role --role-name "$ROLE" --assume-role-policy-document \
    '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"lambda.amazonaws.com"},"Action":"sts:AssumeRole"}]}' \
    >/dev/null && ok "role $ROLE created (waiting 10 s)"; sleep 10
else ok "role $ROLE exists"; fi
for p in service-role/AWSLambdaBasicExecutionRole AmazonS3FullAccess; do
  aws iam attach-role-policy --role-name "$ROLE" --policy-arn "arn:aws:iam::aws:policy/$p"
done

echo "== AWS SDK for pandas layer (AWS-managed: pandas + pyarrow)"
LAYER=$(aws ssm get-parameters-by-path --path /aws/service/aws-sdk-pandas --recursive \
  --query "Parameters[?contains(Name,'/py3.12/x86_64/layer-arn')].[Name,Value]" --output text \
  | sort -V | tail -1 | cut -f2)
[ -n "$LAYER" ] && ok "$LAYER" || { echo "  [FAIL] layer not found"; exit 1; }

echo "== Function $FN (Python 3.12, 512 MB = the limit of new accounts, 5 min max)"
python3 -m zipfile -c /tmp/cs-lambda.zip infra/aws/lambda/live_raw_to_parquet.py
ROLE_ARN="arn:aws:iam::$ACCOUNT:role/$ROLE"
if aws lambda get-function --function-name "$FN" >/dev/null 2>&1; then
  aws lambda update-function-code --function-name "$FN" --zip-file fileb:///tmp/cs-lambda.zip >/dev/null
  aws lambda wait function-updated --function-name "$FN"
  aws lambda update-function-configuration --function-name "$FN" --layers "$LAYER" --memory-size 512 \
    --environment "Variables={BUCKET=$BUCKET}" >/dev/null && ok "function updated"
else
  aws lambda create-function --function-name "$FN" --runtime python3.12 --architectures x86_64 \
    --handler live_raw_to_parquet.handler --role "$ROLE_ARN" --zip-file fileb:///tmp/cs-lambda.zip \
    --timeout 300 --memory-size 512 --layers "$LAYER" --environment "Variables={BUCKET=$BUCKET}" \
    >/dev/null && ok "function created"
fi
aws lambda wait function-active-v2 --function-name "$FN" 2>/dev/null || aws lambda wait function-active --function-name "$FN"
echo "Process everything once:  bash infra/aws/setup_lambda.sh run"
