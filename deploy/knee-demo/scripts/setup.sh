#!/usr/bin/env sh
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
app_hostname="${1:-localhost}"
case "$app_hostname" in *[!A-Za-z0-9.:-]*|'') echo "Use a hostname or IP address" >&2; exit 1;; esac
for command_name in docker mkcert openssl; do
    command -v "$command_name" >/dev/null || { echo "Install/enable $command_name once, then rerun setup." >&2; exit 1; }
done
container_os="$(docker info --format '{{.OSType}}')"
[ "$container_os" = linux ] || { echo "Start Docker Desktop with Linux containers." >&2; exit 1; }
umask 077
mkdir -p local/secrets local/certs local/drift release
chmod 755 release
if [ ! -f local/secrets/signing.key ]; then openssl rand -hex 32 > local/secrets/signing.key; fi
mkcert -install
mkcert -cert-file local/certs/server.crt -key-file local/certs/server.key "$app_hostname" localhost 127.0.0.1 ::1
cp "$(mkcert -CAROOT)/rootCA.pem" local/certs/rootCA.pem
# Host parent directories remain owner-only; the unprivileged container can read its mounts.
chmod 700 local local/secrets local/certs
chmod 644 local/secrets/signing.key local/certs/server.crt local/certs/server.key
bind_address=127.0.0.1
if [ "${2:-}" = "--lan" ]; then bind_address=0.0.0.0; fi
printf 'KNEE_ORIGIN=https://%s:8443\nBIND_ADDRESS=%s\nAPP_IMAGE=knee-demo:local\n' "$app_hostname" "$bind_address" > .env
docker build --target production -t knee-demo:local .
docker image inspect knee-demo:local --format '{{json .}}' > local/image-lock.json
echo "Setup prepared. Use sh scripts/run.sh start. Phone certificate trust remains a manual device step."

