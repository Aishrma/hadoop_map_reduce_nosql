#!/bin/bash

cd "/Users/aaryan/Downloads/Assignment 2/problem_1/Part E"

mkdir -p classes
javac -classpath $(hadoop classpath) -d classes *.java
jar -cvf part_e.jar -C classes/ .

INPUT="../../Wikipedia-EN-20120601_ARTICLES/Wikipedia-EN-20120601_ARTICLES"
TOP50="../Part A/top50words.txt"
CLASS="StripesLocalAggFunction"
LOGFILE="runtimes_${CLASS}.txt"

echo "========================================" > "$LOGFILE"
echo "Running Class: $CLASS" >> "$LOGFILE"
echo "========================================" >> "$LOGFILE"

mkdir -p logs
for d in 1 2 3 4; do
    OUTPUT="output_${CLASS}_d${d}"
    FULL_LOG="logs/${CLASS}_d${d}.log"
    rm -rf "$OUTPUT"
    echo "Starting $CLASS for d=$d..."
    hadoop jar part_e.jar "$CLASS" "$INPUT" "$OUTPUT" $d "$TOP50" > "$FULL_LOG" 2>&1
    grep "Total runtime for d=" "$FULL_LOG" >> "$LOGFILE"
    echo "Finished $CLASS for d=$d. Full log saved to $FULL_LOG"
done

echo -e "\nAll executions completed for $CLASS! Check Part E/$LOGFILE."