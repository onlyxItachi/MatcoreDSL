#!/usr/bin/env bash
# Shared by the Noble native and ARM64 jobs. Retry transport, not verification.
set -euo pipefail

# Temporary trial for two hosted Release jobs. Match the complete runner
# mirror list, not any Ubuntu source containing a familiar hostname.
mirrors=/etc/apt/apt-mirrors.txt
sources=/etc/apt/sources.list.d/ubuntu.sources
matches_order() {
  [[ -f $mirrors && ! -L $mirrors && $(stat -c '%u:%g:%a:%h' "$mirrors") == 0:0:644:1 ]] &&
    cmp -s "$mirrors" <(printf 'http://azure.archive.ubuntu.com/ubuntu/\tpriority:%s\nhttps://archive.ubuntu.com/ubuntu/\tpriority:%s\nhttps://security.ubuntu.com/ubuntu/\tpriority:3\n' "$1" "$2")
}

set_order() {
  sudo sed -i -e "1s/priority:.$/priority:$1/" -e "2s/priority:.$/priority:$2/" "$mirrors" &&
    matches_order "$1" "$2"
}

restore_order() {
  # A failed switch may have left either the original or the new order.
  if matches_order 1 2; then return; fi
  if ! matches_order 2 1 || ! set_order 1 2; then
    echo "Cannot safely restore the runner mirror order" >&2
    exit 1
  fi
  echo "Restored runner mirror order"
}

select_mirror() {
  if [[ ${MDSLC_APT_ARCHIVE_FIRST:-} != 1 ]]; then
    echo "Ubuntu mirrors: runner default"
  elif [[ ${GITHUB_ACTIONS:-} == true && ${RUNNER_ENVIRONMENT:-} == github-hosted &&
          ${RUNNER_OS:-} == Linux && ${RUNNER_ARCH:-} == X64 && -f $sources && ! -L $sources ]] &&
      grep -qx 'ID=ubuntu' /etc/os-release &&
      grep -qx 'VERSION_CODENAME=noble' /etc/os-release &&
      grep -Eq '^URIs:[[:space:]]+mirror\+file:/etc/apt/apt-mirrors\.txt[[:space:]]*$' "$sources" &&
      ! grep -qi '^Enabled:' "$sources" && matches_order 1 2; then
    trap restore_order EXIT
    set_order 2 1
    echo "Ubuntu mirrors: archive first, Azure second, security third"
  else
    echo "Ubuntu mirrors: unrecognized layout or runner; unchanged"
  fi
}

# The runner bounds stalled transfers differently on x64 and ARM.
# Extra retries on the first mirror delay x64 failover.
case "${1:-}" in
  update)
    select_mirror
    apt-config dump Acquire::Retries Acquire::http::Timeout Acquire::https::Timeout
    sudo apt-get -o APT::Update::Error-Mode=any update
    exit 0 ;;
  install)
    select_mirror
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
