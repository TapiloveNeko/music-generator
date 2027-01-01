#!/bin/sh
# 組み立ての記録の終わりを、GitHub の画面の外からも読める印にして出す（.github/workflows/space-test.yml から使う）。1 つの印が長いと途中で切れるので、分けて出す
tail -300 "$1"
tr -d '\000' < "$1" | tr '\r' '\n' | LC_ALL=C sed 's/[^ -~]//g' | grep -v '^ *$' | tail -40 | cut -c1-230 | sed 's/%/%25/g' \
  | awk '{b = b $0 "%0A"} NR % 5 == 0 {n++; print "::error title=" n "::" b; b = ""} END {if (b) print "::error title=" n + 1 "::" b}'
