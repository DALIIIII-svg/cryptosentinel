#!/usr/bin/env bash
# NOTE: this account is denied Glue jobs ("Account ... is denied access"); use infra/aws/setup_lambda.sh instead.
# Step 6 (laptop, once): Glue role + upload the job script + create/update the Glue job.
#   bash infra/aws/setup_glue.sh
# Then run the job with:  bash infra/aws/setup_glue.sh run      (about 2-4 min, a few cents)
set -uo pipefail
cd "$(dirname "$0")/../.."
source infra/aws/common.sh
GLUE_ROLE=CryptoSentinelGlueRole
JOB=cs-live-raw-to-parquet
SCRIPT_KEY=glue/scripts/live_raw_to_parquet.py

if [ "${1:-}" = "run" ]; then
  RUN=$(aws glue start-job-run --job-name "$JOB" --query JobRunId --output text) || exit 1
  echo "started $JOB ($RUN): waiting..."
  while true; do
    ST=$(aws glue get-job-run --job-name "$JOB" --run-id "$RUN" --query JobRun.JobRunState --output text)
    case "$ST" in
      SUCCEEDED) T=$(aws glue get-job-run --job-name "$JOB" --run-id "$RUN" --query JobRun.ExecutionTime --output text)
                 ok "$JOB SUCCEEDED in ${T}s"; exit 0 ;;
      FAILED|ERROR|TIMEOUT|STOPPED)
                 aws glue get-job-run --job-name "$JOB" --run-id "$RUN" --query JobRun.ErrorMessage --output text
                 echo "  [FAIL] $JOB $ST (logs: CloudWatch -> /aws-glue/jobs/error)"; exit 1 ;;
      *) sleep 20 ;;
    esac
  done
fi

echo "== Glue role"
if ! aws iam get-role --role-name "$GLUE_ROLE" >/dev/null 2>&1; then
  aws iam create-role --role-name "$GLUE_ROLE" --assume-role-policy-document \
    '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"glue.amazonaws.com"},"Action":"sts:AssumeRole"}]}' \
    >/dev/null && ok "role $GLUE_ROLE created"; sleep 10
else ok "role $GLUE_ROLE exists"; fi
for p in service-role/AWSGlueServiceRole AmazonS3FullAccess; do
  aws iam attach-role-policy --role-name "$GLUE_ROLE" --policy-arn "arn:aws:iam::aws:policy/$p"
done

echo "== Job script"
aws s3 cp infra/aws/glue/live_raw_to_parquet.py "s3://$BUCKET/$SCRIPT_KEY" >/dev/null && ok "s3://$BUCKET/$SCRIPT_KEY"

echo "== Glue job $JOB (Glue 5.0, 2 x G.1X, Flex = cheaper, max 15 min)"
JOBDEF="{\"Role\":\"$GLUE_ROLE\",\"Command\":{\"Name\":\"glueetl\",\"ScriptLocation\":\"s3://$BUCKET/$SCRIPT_KEY\",\"PythonVersion\":\"3\"},
  \"DefaultArguments\":{\"--bucket\":\"$BUCKET\",\"--job-language\":\"python\",\"--TempDir\":\"s3://$BUCKET/glue/tmp/\"},
  \"GlueVersion\":\"5.0\",\"WorkerType\":\"G.1X\",\"NumberOfWorkers\":2,\"Timeout\":15,\"MaxRetries\":0,\"ExecutionClass\":\"FLEX\"}"
if aws glue get-job --job-name "$JOB" >/dev/null 2>&1; then
  aws glue update-job --job-name "$JOB" --job-update "$JOBDEF" >/dev/null && ok "job updated"
else
  aws glue create-job --name "$JOB" --cli-input-json "$(echo "$JOBDEF" | sed "s/^{/{\"Name\":\"$JOB\",/")" >/dev/null && ok "job created"
fi
echo "Run it:  bash infra/aws/setup_glue.sh run"
