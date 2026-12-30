#!/usr/bin/env bash
# Shared by the Noble native and ARM64 jobs. Retry transport, not verification.
set -euo pipefail

# The runner bounds stalled transfers differently on x64 and ARM.
# Extra retries on the first mirror delay x64 failover.
case "${1:-}" in
  update)
    apt-config dump Acquire::Retries Acquire::http::Timeout Acquire::https::Timeout
    sudo apt-get -o APT::Update::Error-Mode=any update
    exit 0 ;;
  install)
    shift
    sudo apt-get install -y --no-install-recommends "$@"
    exit 0 ;;
  setup) arch='' ;;
  setup-arm64) arch='arch=arm64 ' ;;
  *) echo "Expected setup, setup-arm64, update or install" >&2; exit 2 ;;
esac

stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
curl -q --fail --show-error --silent --location --proto '=https' --proto-redir '=https' \
  --retry 3 --retry-all-errors --retry-max-time 90 --connect-timeout 10 --max-time 30 \
  --max-filesize 1048576 --output "$stage/key" https://apt.llvm.org/llvm-snapshot.gpg.key

# https://apt.llvm.org/ publishes the archive primary fingerprint. A matching
# subkey, secret key or one matching key among several is not sufficient.
pin=6084F3CF814B57C1CF12EFD515CF4D18AF4F7421
gpg_cmd=(gpg --batch --no-options --no-autostart --homedir "$stage")
if ! "${gpg_cmd[@]}" --with-colons --show-keys "$stage/key" |
  awk -F: -v pin="$pin" '
    $1 == "pub" { count++; primary = NR+1 }
    $1 == "sec" || $1 == "ssb" { secret = 1 }
    $1 == "fpr" && NR == primary && $10 == pin { matched = 1 }
    END { exit (count != 1 || secret || !matched) }
  '; then
  echo "Expected only the LLVM public archive key $pin" >&2
  exit 1
fi

# Install only GnuPG's public export, never the downloaded bytes.
"${gpg_cmd[@]}" --import-options import-minimal --import "$stage/key"
"${gpg_cmd[@]}" --export "$pin" > "$stage/archive.gpg"
test -s "$stage/archive.gpg"
keyring=/etc/apt/keyrings/apt.llvm.org.gpg
echo "deb [${arch}signed-by=$keyring] https://apt.llvm.org/noble/ llvm-toolchain-noble-21 main" > "$stage/archive.list"
sudo install -D -m 0644 "$stage/archive.gpg" "$keyring"
sudo install -m 0644 "$stage/archive.list" /etc/apt/sources.list.d/apt.llvm.org.list
