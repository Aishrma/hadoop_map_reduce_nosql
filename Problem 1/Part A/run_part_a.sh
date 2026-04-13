#!/bin/bash
export HADOOP_CLASSPATH=$(hadoop classpath)
mkdir -p classes jars logs

echo "Compiling TopFreqWords.java..."
javac -source 8 -target 8 -cp $HADOOP_CLASSPATH -d classes TopFreqWords.java 2>&1 | tee logs/compile.log
echo "Packaging into jar..."
jar -cvf jars/topfreqwords.jar -C classes/ . 2>&1 | tee logs/jar.log

# HDFS SETUP
ASS2_DIR="/mnt/c/Users/Aishwarya Sharma/Desktop/College Work/Semester 6/NoSql/Ass2"

echo "Ensuring HDFS directories exist..."
hdfs dfs -mkdir -p /user/hadoop/wikipedia/input

# Check if data already uploaded
hdfs dfs -test -e /user/hadoop/wikipedia/input/A.txt 2>/dev/null
if [ $? -ne 0 ]; then
    echo "Uploading Wikipedia articles to HDFS..."
    cd "$ASS2_DIR/Wikipedia-EN-20120601_ARTICLES/Wikipedia-EN-20120601_ARTICLES" || exit
    hdfs dfs -put *.txt /user/hadoop/wikipedia/input/
    cd "$ASS2_DIR/Problem 1/Part A"
fi

hdfs dfs -test -e /user/hadoop/stopwords.txt 2>/dev/null
if [ $? -ne 0 ]; then
    echo "Uploading stopwords to HDFS..."
    cd "$ASS2_DIR" || exit
    hdfs dfs -put stopwords.txt /user/hadoop/
    cd "$ASS2_DIR/Problem 1/Part A"
fi

echo "Removing previous output directory..."
hdfs dfs -rm -r /user/hadoop/output_1a 2>/dev/null

echo "Running MapReduce Job..."
hadoop jar jars/topfreqwords.jar TopFreqWords \
    /user/hadoop/wikipedia/input \
    /user/hadoop/output_1a \
    -skipstopwords /user/hadoop/stopwords.txt 2>&1 | tee logs/run.log

echo "Extracting top 50 words..."
hdfs dfs -cat /user/hadoop/output_1a/part-r-00000 \
    | sort -t$'\t' -k2 -rn \
    | head -50 \
    | tee top50words.txt | tee logs/top50.log

hdfs dfs -put -f top50words.txt /user/hadoop/

echo "Process completed successfully."
