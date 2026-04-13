#!/bin/bash

# Exit on any error
set -e

# Get the absolute path of the project root
PROJECT_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$PROJECT_ROOT"

echo "--- 1. Setting up Environment ---"
# Source the existing environment configuration
. "part_2/files/setup_env.sh"

# Explicitly ensure variables use the new part_2 path
export HADOOP_HOME="$PROJECT_ROOT/part_2/hadoop-3.3.6"
export CLASSPATH=".:$PROJECT_ROOT/part_2/build:$HADOOP_CP:$OPENNLP_JAR"
export HADOOP_CLASSPATH=".:$PROJECT_ROOT/part_2/build:$OPENNLP_JAR"

echo "--- 2. Compiling Source Code ---"
# Run the existing compilation script
bash "part_2/files/compile_all.sh"

echo "--- 3. Creating JAR File ---"
# Create the JAR from the compiled classes in part_2/build
jar -cvf "part_2/assignment.jar" -C "part_2/build" .

echo "--- 4. Cleaning Previous Results ---"
# Removes output from previous MapReduce runs and the top100 file
rm -rf output_task_a output_task_b top100.tsv

echo "--- 5. Running MapReduce Job (Problem2) ---"
# Paths updated to use part_2
INPUT_DIR="$PROJECT_ROOT/part_2/data/docs/Wikipedia-EN-20120601_ARTICLES"
STOPWORDS="$PROJECT_ROOT/part_2/data/stopwords.txt"
OUTPUT_A="$PROJECT_ROOT/output_task_a"
OUTPUT_B="$PROJECT_ROOT/output_task_b"

# Run the Hadoop job
# Arguments: <input> <output_a> <output_b> <stopwords>
hadoop jar "$PROJECT_ROOT/part_2/assignment.jar" Problem2 "$INPUT_DIR" "$OUTPUT_A" "$OUTPUT_B" "$STOPWORDS"

echo "--- Execution Complete ---"
echo "Job finished successfully."
echo "Task A results: output_task_a/"
echo "Task B results: output_task_b/"
