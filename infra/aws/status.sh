#!/usr/bin/env bash
# Read-only overview: what exists, and what is costing money RIGHT NOW ([$$$]). Changes nothing.
#   bash infra/aws/status.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
source infra/aws/common.sh
BILL=0
echo "Account $ACCOUNT | region $AWS_REGION"
echo "== EC2"
aws ec2 describe-instances --filters "Name=instance-state-name,Values=pending,running,stopping,stopped" \
  --query 'Reservations[].Instances[].[InstanceId,State.Name,InstanceType,Tags[?Key==`Name`]|[0].Value]' --output text |
while read -r id state type name; do
  case "$state" in running|pending) cost "$id $name $type $state";; *) ok "$id $name $type $state (only its disk is billed, ~\$1.70/month)";; esac
done
[ "$(aws ec2 describe-instances --filters Name=instance-state-name,Values=running,pending --query 'length(Reservations[])' --output text)" != "0" ] && BILL=1
echo "== SageMaker"
EPS=$(aws sagemaker list-endpoints --query 'Endpoints[].EndpointName' --output text)
[ -z "$EPS" ] && ok "no endpoints"
for ep in $EPS; do
  if is_serverless "$ep"; then ok "endpoint $ep serverless (billed per request only)"
  else cost "endpoint $ep (billed per hour)"; BILL=1; fi
done
JOBS=$(aws sagemaker list-training-jobs --status-equals InProgress --query 'TrainingJobSummaries[].TrainingJobName' --output text)
[ -z "$JOBS" ] && ok "no training job running" || { cost "training jobs running: $JOBS (they stop by themselves)"; BILL=1; }
NB=$(aws sagemaker list-notebook-instances --status-equals InService --query 'NotebookInstances[].NotebookInstanceName' --output text)
[ -z "$NB" ] && ok "no notebook running" || { cost "notebooks running: $NB"; BILL=1; }
echo "== Unattached public IPs / volumes (billed even when idle)"
EIP=$(aws ec2 describe-addresses --query 'Addresses[?AssociationId==null].PublicIp' --output text)
[ -z "$EIP" ] && ok "none" || { cost "unattached Elastic IPs: $EIP"; BILL=1; }
VOL=$(aws ec2 describe-volumes --filters Name=status,Values=available --query 'Volumes[].VolumeId' --output text)
[ -z "$VOL" ] || warn "detached disks: $VOL"
echo "== Pay-per-use (near zero when idle)"
SIZE=$(aws s3 ls "s3://$BUCKET" --recursive --summarize 2>/dev/null | awk '/Total Size/ {print $3}')
[ -n "$SIZE" ] && ok "s3://$BUCKET $(numfmt --to=iec "$SIZE" 2>/dev/null || echo "$SIZE bytes")" || warn "bucket $BUCKET missing"
ok "DynamoDB tables: $(aws dynamodb list-tables --query 'TableNames' --output text | tr '\t' ' ')"
echo
[ "$BILL" = 1 ] && echo "Something is billing by the hour: bash infra/aws/stop_session.sh" \
               || echo "Nothing billing by the hour. Safe to leave."
