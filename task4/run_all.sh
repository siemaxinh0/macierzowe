#!/bin/sh
# Pelny przebieg zadania 4 na macOS/Linux (kilkanascie sekund): kompilacja, przyklad reczny,
# test poprawnosci, pomiary dla siatki 3D (k = 2, 3, 4), wykresy i sprawozdanie.
# Uruchomienie (z folderu task4):  ./run_all.sh
cd "$(dirname "$0")" || exit 1
./build.sh || exit 1
D=report/data
mkdir -p $D report/out report/out/r4

./bin/hmat --example > $D/example.txt
./bin/hmat --check > $D/check.txt || { cat $D/check.txt; exit 1; }
./bin/hmat --grid report/out/grid > $D/grid.csv          # r = 1: wyniki glowne
./bin/hmat --grid report/out/r4/grid 4 > $D/grid_r4.csv  # r = 4: do porownania
cat $D/grid.csv

cd report || exit 1
PY=/opt/anaconda3/bin/python
[ -x $PY ] || PY=python3
$PY make_plots.py && tectonic sprawozdanie.tex
