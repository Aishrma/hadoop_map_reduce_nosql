#!/bin/bash
# Get the absolute path of the 'Part 2' directory
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )/.." >/dev/null 2>&1 && pwd )"

export JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64/
export HADOOP_HOME="$DIR/hadoop-3.3.6"
export PATH="$PATH:$HADOOP_HOME/bin"
export OPENNLP_JAR="$DIR/libs/opennlp-tools-1.9.3.jar"

# Manually construct classpath
HADOOP_CP="$HADOOP_HOME/etc/hadoop"
HADOOP_CP="$HADOOP_CP:$HADOOP_HOME/share/hadoop/common/lib/*"
HADOOP_CP="$HADOOP_CP:$HADOOP_HOME/share/hadoop/common/*"
HADOOP_CP="$HADOOP_CP:$HADOOP_HOME/share/hadoop/hdfs"
HADOOP_CP="$HADOOP_CP:$HADOOP_HOME/share/hadoop/hdfs/lib/*"
HADOOP_CP="$HADOOP_CP:$HADOOP_HOME/share/hadoop/hdfs/*"
HADOOP_CP="$HADOOP_CP:$HADOOP_HOME/share/hadoop/mapreduce/*"
HADOOP_CP="$HADOOP_CP:$HADOOP_HOME/share/hadoop/yarn/*"

FULL_CP="$HADOOP_CP:$OPENNLP_JAR:."

mkdir -p "$DIR/build"
echo "Compiling all files to 'build/' directory..."
javac -d "$DIR/build" -cp "$FULL_CP" "$DIR/src"/*.java

if [ $? -eq 0 ]; then
    echo "All files compiled successfully."
else
    echo "Compilation failed."
fi
