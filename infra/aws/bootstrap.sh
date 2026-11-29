#!/usr/bin/env bash
# Step 3: create every AWS resource CryptoSentinel needs, in one go. Safe to run again:
# what already exists is kept. Run from your laptop (WSL) after `aws configure`.
#   EMAIL=you@example.com bash infra/aws/bootstrap.sh
# Creates: S3 bucket, SNS topic (+ e-mail), Glue database, IAM roles, SSH key,
#          security group (SSH + dashboard from YOUR IP only), one EC2 instance (Ubuntu 24.04, biggest Free-plan type).
# DynamoDB tables and Kafka topics are created later on the instance with `make init`.
set -uo pipefail
cd "$(dirname "$0")/../.."
source infra/aws/common.sh
echo "Account $ACCOUNT | region $AWS_REGION | bucket $BUCKET"

echo "== S3 bucket"
if aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null; then ok "s3://$BUCKET exists"
elif [ "$AWS_REGION" = "us-east-1" ]; then aws s3api create-bucket --bucket "$BUCKET" >/dev/null && ok "s3://$BUCKET created"
else aws s3api create-bucket --bucket "$BUCKET" \
       --create-bucket-configuration LocationConstraint="$AWS_REGION" >/dev/null && ok "s3://$BUCKET created"; fi
aws s3api put-public-access-block --bucket "$BUCKET" --public-access-block-configuration \
  BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true

echo "== SNS topic (alert e-mails)"
TOPIC=$(aws sns create-topic --name "$TOPIC_NAME" --query TopicArn --output text) && ok "$TOPIC"
if [ -n "${EMAIL:-}" ]; then
  if aws sns list-subscriptions-by-topic --topic-arn "$TOPIC" --query 'Subscriptions[].Endpoint' \
       --output text | grep -qi "$EMAIL"; then ok "$EMAIL already subscribed"
  else aws sns subscribe --topic-arn "$TOPIC" --protocol email --notification-endpoint "$EMAIL" >/dev/null \
       && ok "confirmation e-mail sent to $EMAIL: click the link in it"; fi
else warn "no EMAIL given: rerun with EMAIL=you@example.com to receive alerts"; fi

echo "== Glue database (catalog for Athena)"
aws glue get-database --name "$GLUE_DB" >/dev/null 2>&1 && ok "database $GLUE_DB exists" \
  || { aws glue create-database --database-input "Name=$GLUE_DB" && ok "database $GLUE_DB created"; }

echo "== IAM roles"
make_role() {  # name, service principal, policies...
  local role=$1 svc=$2; shift 2
  if ! aws iam get-role --role-name "$role" >/dev/null 2>&1; then
    aws iam create-role --role-name "$role" --assume-role-policy-document \
      "{\"Version\":\"2012-10-17\",\"Statement\":[{\"Effect\":\"Allow\",\"Principal\":{\"Service\":\"$svc\"},\"Action\":\"sts:AssumeRole\"}]}" \
      >/dev/null && ok "role $role created"
  else ok "role $role exists"; fi
  for p in "$@"; do aws iam attach-role-policy --role-name "$role" --policy-arn "arn:aws:iam::aws:policy/$p"; done
}
make_role "$SM_ROLE" sagemaker.amazonaws.com AmazonSageMakerFullAccess AmazonS3FullAccess
make_role "$EC2_ROLE" ec2.amazonaws.com AmazonS3FullAccess AmazonDynamoDBFullAccess AmazonSNSFullAccess \
  AmazonSageMakerFullAccess AWSGlueConsoleFullAccess AmazonAthenaFullAccess
# EC2 needs to hand the SageMaker role to training jobs it launches
aws iam put-role-policy --role-name "$EC2_ROLE" --policy-name pass-sagemaker-role --policy-document \
  "{\"Version\":\"2012-10-17\",\"Statement\":[{\"Effect\":\"Allow\",\"Action\":\"iam:PassRole\",\"Resource\":\"arn:aws:iam::$ACCOUNT:role/$SM_ROLE\"}]}"
if ! aws iam get-instance-profile --instance-profile-name "$EC2_ROLE" >/dev/null 2>&1; then
  aws iam create-instance-profile --instance-profile-name "$EC2_ROLE" >/dev/null
  aws iam add-role-to-instance-profile --instance-profile-name "$EC2_ROLE" --role-name "$EC2_ROLE"
  ok "instance profile created (waiting 15 s for IAM to propagate)"; sleep 15
else ok "instance profile exists"; fi

echo "== SSH key"
if aws ec2 describe-key-pairs --key-names "$KEY_NAME" >/dev/null 2>&1; then
  [ -f "$KEY_FILE" ] && ok "key $KEY_NAME exists ($KEY_FILE)" \
    || warn "key $KEY_NAME exists in AWS but $KEY_FILE is missing: delete the key pair in EC2 and rerun"
else
  mkdir -p "$HOME/.ssh"
  aws ec2 create-key-pair --key-name "$KEY_NAME" --query KeyMaterial --output text > "$KEY_FILE"
  chmod 400 "$KEY_FILE"; ok "key saved to $KEY_FILE (never share or commit it)"
fi

echo "== Security group (SSH + dashboard from your IP only)"
VPC=$(aws ec2 describe-vpcs --filters Name=is-default,Values=true --query 'Vpcs[0].VpcId' --output text)
SG=$(aws ec2 describe-security-groups --filters "Name=group-name,Values=$SG_NAME" "Name=vpc-id,Values=$VPC" \
     --query 'SecurityGroups[0].GroupId' --output text 2>/dev/null)
if [ -z "$SG" ] || [ "$SG" = "None" ]; then
  SG=$(aws ec2 create-security-group --group-name "$SG_NAME" --description "CryptoSentinel" \
       --vpc-id "$VPC" --query GroupId --output text) && ok "$SG_NAME created ($SG)"
else ok "$SG_NAME exists ($SG)"; fi
IP="$(my_ip)/32"
for port in 22 8501; do
  aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port $port --cidr "$IP" \
    >/dev/null 2>&1 && ok "port $port open to $IP" || ok "port $port already open to $IP"
done

echo "== EC2 instance"
IID=$(instance_id)
if [ -z "$IID" ] || [ "$IID" = "None" ]; then
  # Free plan accounts may only launch "free tier eligible" types: pick the biggest one allowed.
  if [ -z "${INSTANCE_TYPE:-}" ]; then
    ELIGIBLE=" $(aws ec2 describe-instance-types --filters Name=free-tier-eligible,Values=true \
               --query 'InstanceTypes[].InstanceType' --output text | tr '\t\n' '  ') "
    for t in m7i-flex.large c7i-flex.large t3.medium t3.small; do
      case "$ELIGIBLE" in *" $t "*) INSTANCE_TYPE=$t; break ;; esac
    done
    INSTANCE_TYPE=${INSTANCE_TYPE:-t3.medium}
    ok "instance type $INSTANCE_TYPE (allowed on this account:$ELIGIBLE)"
  fi
  AMI=$(aws ssm get-parameter --name /aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id \
        --query Parameter.Value --output text)
  IID=$(aws ec2 run-instances --image-id "$AMI" --instance-type "$INSTANCE_TYPE" \
        --key-name "$KEY_NAME" --security-group-ids "$SG" --iam-instance-profile "Name=$EC2_ROLE" \
        --metadata-options HttpTokens=required,HttpPutResponseHopLimit=2 \
        --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=20,VolumeType=gp3,DeleteOnTermination=true}' \
        --user-data file://infra/aws/user-data.sh \
        --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$NAME},{Key=project,Value=cryptosentinel}]" \
        --query 'Instances[0].InstanceId' --output text)
  [ -n "$IID" ] && [ "$IID" != "None" ] || { echo "  [FAIL] the instance was not created (error above)"; exit 1; }
  ok "instance $IID launched (setup takes ~3 min)"
else
  ok "instance $IID exists"
  aws ec2 start-instances --instance-ids "$IID" >/dev/null
fi
aws ec2 wait instance-running --instance-ids "$IID"
PUBIP=$(aws ec2 describe-instances --instance-ids "$IID" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)

cat <<MSG

== Done. Keep these values:
  S3_BUCKET=$BUCKET
  SNS_TOPIC_ARN=$TOPIC
  AWS_REGION=$AWS_REGION

Connect (wait ~3 min the first time, while the instance installs Docker and Python):
  ssh -i $KEY_FILE ubuntu@$PUBIP

At the end of EVERY session:  bash infra/aws/stop_session.sh
MSG
