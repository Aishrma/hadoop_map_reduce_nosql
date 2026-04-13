#!/bin/bash
# Get the absolute path of the 'Part 2' directory
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )/.." >/dev/null 2>&1 && pwd )"

export JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64/
export HADOOP_HOME="$DIR/hadoop-3.3.6"
export PATH="$PATH:$HADOOP_HOME/bin:$HADOOP_HOME/sbin"
export OPENNLP_JAR="$DIR/libs/opennlp-tools-1.9.3.jar"

# Manually construct classpath to include mapreduce and hdfs
HADOOP_CP="$HADOOP_HOME/etc/hadoop"
HADOOP_CP="$HADOOP_CP:$HADOOP_HOME/share/hadoop/common/lib/*"
HADOOP_CP="$HADOOP_CP:$HADOOP_HOME/share/hadoop/common/*"
HADOOP_CP="$HADOOP_CP:$HADOOP_HOME/share/hadoop/hdfs"
HADOOP_CP="$HADOOP_CP:$HADOOP_HOME/share/hadoop/hdfs/lib/*"
HADOOP_CP="$HADOOP_CP:$HADOOP_HOME/share/hadoop/hdfs/*"
HADOOP_CP="$HADOOP_CP:$HADOOP_HOME/share/hadoop/mapreduce/*"
HADOOP_CP="$HADOOP_CP:$HADOOP_HOME/share/hadoop/yarn/*"

export CLASSPATH=".:$DIR/build:$HADOOP_CP:$OPENNLP_JAR"
export HADOOP_CLASSPATH=".:$DIR/build:$OPENNLP_JAR"

echo "Environment set up for Hadoop and OpenNLP (Refactored structure)."
echo "JAVA_HOME: $JAVA_HOME"
echo "HADOOP_HOME: $HADOOP_HOME"
echo "CLASSPATH and HADOOP_CLASSPATH updated."
