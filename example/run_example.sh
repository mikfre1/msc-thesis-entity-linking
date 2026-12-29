#!/usr/bin/env bash
# Every step of the pipeline on the invented example corpus.
#
#   bash example/run_example.sh [work directory]
#
# The work directory (default: ~/entity-linking-example) must be new or empty:
# the test split runs once, so a second run in the same place is refused.
# Set NCIT to an existing Thesaurus.txt to skip its download.
#
# Needs the packages of requirements.txt and torch. Downloads NCIt (about
# 100 MB) and the five models (about 8 GB) on the first run. On a CPU the
# whole run takes about an hour, most of it encoding NCIt's names for SapBERT
# and BioLORD; a GPU makes it minutes.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${1:-$HOME/entity-linking-example}"
mkdir -p "$WORK"
WORK="$(cd "$WORK" && pwd)"
if [ -e "$WORK/outputs" ]; then
    echo "$WORK already holds a run: choose a new work directory" >&2
    exit 1
fi

# The thesis settings, except that the invented documents are short: the
# shortest chunk kept is 20 words instead of 150.
{
    echo "data_root: corpus"
    echo "work_root: ."
    echo "gold:"
    echo "  min_words: {document: 20, slide: 20}"
    echo "retrieval:"
    echo "  questions: $REPO/example/questions.jsonl"
    if [ -n "${NCIT:-}" ]; then
        echo "kb:"
        echo "  ncit_thesaurus: $NCIT"
    fi
} > "$WORK/config.yaml"

cd "$REPO"
run() { echo; echo "### $*"; python -m pipeline --config "$WORK/config.yaml" "$@"; }

python example/make_example.py corpus "$WORK/corpus"
run convert
run language
run stats
[ -n "${NCIT:-}" ] || run fetch-kb
run ner
run coverage --skip-missing                 # NCIt only: NCBI and SNOMED CT are not fetched
python example/make_example.py gold --config "$WORK/config.yaml"
run link --split dev
run link --split test --final
run link-encoders --splits dev test --final
run link-corpus
run corpus-encoders
run explore
run retrieval --split dev
run retrieval --split test --final
run retrieval-encoders --split dev
run retrieval-encoders --split test --final
run representation --split dev
run representation --split test --final

echo
echo "done: the reports are in $WORK/reports/"
