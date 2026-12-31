#!/bin/sh
# Makes the recordings for the benchmarks from the official FLAC test files:
#	corpus.sh FILES DIR
# FILES is a clone of github.com/ietf-wg-cellar/flac-test-files.
set -e
cut() { flac -s -f -d $3 "$files/subset/$1"*.flac -o "$dir/$2.wav"; }
files=$1 dir=$2
mkdir -p "$dir"
cut 55 "CD, choir" --until=0:20
cut 24 "CD, band" --until=0:15
cut 02 "CD, short"
cut 28 "96 kHz, 24 bits"
cut 33 "192 kHz, 24 bits" --until=0:04
cut 41 "5.1 channels"
cut 60 "Mono"
