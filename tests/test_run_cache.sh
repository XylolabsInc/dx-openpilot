#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# scripts/run.sh against a cached model: equal, different, offline, unlisted, --model. A stand-in curl serves files from a folder; no network, no card.
set -uo pipefail

RUN="$(cd -- "$(dirname -- "$0")/.." && pwd)/scripts/run.sh"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
F=driving/x/x.dxnn; CACHED="$T/cache/Xylolabs__openpilot-DEEPX/$F"; bad=0
mkdir -p "$T/bin" "$T/hub/driving/x" "$(dirname "$CACHED")"
cat > "$T/bin/curl" <<'C'
#!/usr/bin/env bash
while [[ $# -gt 0 ]]; do case "$1" in -o) out=$2; shift 2 ;; --max-time) shift 2 ;; http*) url=$1; shift ;; *) shift ;; esac; done
echo "${url##*/main/}" >> "$HUB/../requests"
[[ ! -e "$HUB/../offline" ]] && cp "$HUB/${url##*/main/}" "$out" 2>/dev/null || exit 6
C
chmod +x "$T/bin/curl"; export HUB="$T/hub" PATH="$T/bin:$PATH"

setup() { rm -f "$T/offline"; : > "$T/requests"; echo new > "$HUB/$F"; echo "$1" > "$CACHED"; manifest "$F"; }
manifest() { python3 -c 'import hashlib,json,sys; print(json.dumps({"artifacts":[{"filename":sys.argv[1],"sha256":hashlib.sha256(b"new\n").hexdigest()}]}))' "$1" > "$HUB/MANIFEST.json"; }
run() { out=$("$RUN" --download-only --cache-dir "$T/cache" --file "$F" "$@" 2> "$T/err"); rc=$?; }
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; cat "$T/err"; bad=1; fi; }

setup new; run
check "equal: kept, no warning" '[[ $rc = 0 && $out = "$CACHED" && ! -s $T/err && $(cat "$T/requests") = MANIFEST.json ]]'
setup old; run
check "different: fetched again" '[[ $rc = 0 && $out = "$CACHED" && $(cat "$CACHED") = new ]] && grep -q "not the published file" "$T/err"'
setup old; rm "$HUB/$F"; run
check "different, download fails: error, file untouched" '[[ $rc = 1 && -z $out && $(cat "$CACHED") = old ]]'
setup old; touch "$T/offline"; run
check "offline: kept with a warning" '[[ $rc = 0 && $out = "$CACHED" && $(cat "$CACHED") = old ]] && grep -q "Warning.*offline" "$T/err"'
setup old; manifest other.dxnn; run
check "no entry: kept with a warning" '[[ $rc = 0 && $(cat "$CACHED") = old ]] && grep -q "Warning: no SHA-256" "$T/err"'
setup old; rm "$CACHED"; run
check "not cached: fetched" '[[ $rc = 0 && $(cat "$CACHED") = new ]]'
setup old; echo mine > "$T/mine.dxnn"; run --model "$T/mine.dxnn"
check "--model: used as it is, nothing requested" '[[ $rc = 0 && $out = "$T/mine.dxnn" && ! -s $T/requests && ! -s $T/err ]]'
exit $bad
