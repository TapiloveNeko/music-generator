#!/bin/sh
# 組み立ての記録の終わりを、GitHub の画面の外からも読める印にして出す（.github/workflows/space-test.yml から使う）
tail -400 "$1"
M=$(grep -iE "error|not found|no matching|conflict|failed|denied|killed|EBADENGINE" "$1" | tail -25 | cut -c1-300; echo "-----"; tail -12 "$1" | cut -c1-300)
echo "::error title=失敗した所::$(printf '%s' "$M" | sed 's/%/%25/g' | awk '{printf "%s%%0A", $0}')"
