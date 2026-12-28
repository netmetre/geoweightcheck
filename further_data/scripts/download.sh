#!/bin/sh
# usage: sh download.sh DOWNLOAD_FOLDER   (about 900 MB)
set -e
mkdir -p "$1"/ossl "$1"/srdb "$1"/gla "$1"/wod "$1"/usa; SUMS=$(cd "$(dirname "$0")/.." && pwd)/data_tables/SHA256SUMS_downloads.txt; cd "$1"
B=https://storage.googleapis.com/soilspec4gg-public
curl -sSf -o ossl/site.csv.gz $B/ossl_soilsite_L0_v1.2.csv.gz
curl -sSf -o ossl/lab.csv.gz $B/ossl_soillab_L1_v1.2.csv.gz
curl -sSfL -o srdb/data.csv https://raw.githubusercontent.com/bpbond/srdb/master/srdb-data.csv
curl -sSfL https://gitlab.com/wgms/glathida/-/archive/bf0dbfc41b9577941b98e9fc62833b706605322d/glathida.tar.gz | tar xz -C gla --strip-components=1
for y in 2008 2009 2010 2011 2012; do curl -sSf -o wod/osd_$y.nc https://noaa-wod-pds.s3.amazonaws.com/$y/wod_osd_$y.nc; done
curl -sSf https://registry.npmjs.org/us-atlas/-/us-atlas-3.0.1.tgz | tar xz -C usa
sha256sum ossl/* srdb/* wod/* gla/data/point.csv gla/data/glacier.csv usa/package/states-10m.json > SHA256SUMS
# files that differ from the ones used are reported as FAILED
[ -z "$SUMS" ] || sha256sum -c "$SUMS" || true
