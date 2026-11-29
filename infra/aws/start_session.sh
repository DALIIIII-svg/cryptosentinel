#!/usr/bin/env bash
# Start of every AWS work session (laptop): start the instance, open SSH/dashboard to your
# current IP (home IPs change), print how to connect.   bash infra/aws/start_session.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
source infra/aws/common.sh
IID=$(instance_id)
[ -z "$IID" ] || [ "$IID" = "None" ] && { echo "No instance: run infra/aws/bootstrap.sh first"; exit 1; }
SG=$(aws ec2 describe-security-groups --filters "Name=group-name,Values=$SG_NAME" --query 'SecurityGroups[0].GroupId' --output text)
IP="$(my_ip)/32"
for port in 22 8501; do
  aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port $port --cidr "$IP" >/dev/null 2>&1 || true
done
aws ec2 start-instances --instance-ids "$IID" >/dev/null
echo "Starting $IID ..."; aws ec2 wait instance-running --instance-ids "$IID"
PUBIP=$(aws ec2 describe-instances --instance-ids "$IID" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
echo "Running. Your IP $IP is allowed."
echo "  ssh -i $KEY_FILE ubuntu@$PUBIP"
echo "  dashboard (once started): http://$PUBIP:8501"
echo "End of session:  bash infra/aws/stop_session.sh"
