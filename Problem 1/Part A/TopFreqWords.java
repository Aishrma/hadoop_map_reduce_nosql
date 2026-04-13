import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;
import java.net.URI;
import java.util.HashSet;
import java.util.Set;

import javax.naming.Context;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.IntWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.Mapper;
import org.apache.hadoop.mapreduce.Reducer;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;
import org.apache.hadoop.util.StringUtils;

/**
 * Problem 1a: Identify the top 50 most frequently occurring (non-stop) words
 * from the Wikipedia dump using the Pairs approach with distributed caching
 * for stop-word elimination (as demonstrated in WordCount2.java).
 *
 * Usage:
 *   hadoop jar topfreqwords.jar TopFreqWords <input> <output> -skipstopwords <stopwords_path>
 *
 * After the job finishes, extract the top 50 with:
 *   hdfs dfs -cat <output>/part-r-00000 | sort -t$'\t' -k2 -rn | head -50 > top50words.txt
 */
public class TopFreqWords {

    // -----------------------------------------------------------------------
    // Mapper — Tokenizes lines, filters stop-words via distributed cache
    // -----------------------------------------------------------------------
    public static class TokenizerMapper
            extends Mapper<Object, Text, Text, IntWritable> {

        private static final IntWritable ONE = new IntWritable(1);
        private final Text word = new Text();

        /** Stop-words loaded from distributed cache (same approach as WordCount2.java). */
        private Set<String> stopWords = new HashSet<String>();

        /**
         * setup() — Loads stop-words from distributed cache files.
         * Uses the same pattern as WordCount2.java:
         *   conf.getBoolean → getCacheFiles → read each file
         */
        @Override
        public void setup(Context context) throws IOException, InterruptedException {
            Configuration conf = context.getConfiguration();
            if (conf.getBoolean("wordcount.skip.stopwords", false)) {
               // URI[] cacheFiles = Job.getInstance(conf).getCacheFiles();
                URI[] cacheFiles = context.getCacheFiles();
                if (cacheFiles != null) {
                    for (URI uri : cacheFiles) {
                        Path p = new Path(uri.getPath());
                        loadStopWords(p.getName());
                    }
                }
            }
        }

        /**
         * Read stop-words from the local (cached) file — one word per line.
         * Mirrors parseSkipFile() from WordCount2.java.
         */
        private void loadStopWords(String fileName) {
            try {
                BufferedReader br = new BufferedReader(new FileReader(fileName));
                String line;
                while ((line = br.readLine()) != null) {
                    String sw = line.trim().toLowerCase();
                    if (!sw.isEmpty()) {
                        stopWords.add(sw);
                    }
                }
                br.close();
            } catch (IOException e) {
                System.err.println("Error loading stop-words: "
                        + StringUtils.stringifyException(e));
            }
        }

        /**
         * map() — Tokenizes each line and emits (word, 1) pairs.
         * Excludes: stop-words, purely numeric tokens, single-character tokens.
         */
        @Override
        public void map(Object key, Text value, Context context)
                throws IOException, InterruptedException {
            // Convert the whole line to lowercase
            String line = value.toString().toLowerCase();
            // Tokenize on any non-alphanumeric character
            String[] tokens = line.split("[^a-z0-9]+");
            for (String token : tokens) {
                if (token.isEmpty()) continue;
                // Skip stop-words
                if (stopWords.contains(token)) continue;
                // Skip pure-numeric tokens
                if (token.matches("\\d+")) continue;
                // Skip single-character tokens (noise)
                if (token.length() < 2) continue;
                word.set(token);
                context.write(word, ONE);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Reducer — Sums counts per word
    // -----------------------------------------------------------------------
    public static class IntSumReducer
            extends Reducer<Text, IntWritable, Text, IntWritable> {

        private final IntWritable result = new IntWritable();

        @Override
        public void reduce(Text key, Iterable<IntWritable> values, Context context)
                throws IOException, InterruptedException {
            int sum = 0;
            for (IntWritable val : values) {
                sum += val.get();
            }
            result.set(sum);
            context.write(key, result);
        }
    }

    // -----------------------------------------------------------------------
    // Driver
    // -----------------------------------------------------------------------
    public static void main(String[] args) throws Exception {
        if (args.length < 2) {
            System.err.println("Usage: TopFreqWords <input> <output> [-skipstopwords <stopwords_hdfs_path>]");
            System.exit(1);
        }

        Configuration conf = new Configuration();
        Job job = Job.getInstance(conf, "Top Frequent Words (Problem 1a)");
        job.setJarByClass(TopFreqWords.class);

        job.setMapperClass(TokenizerMapper.class);
        job.setCombinerClass(IntSumReducer.class);   // local aggregation via combiner
        job.setReducerClass(IntSumReducer.class);

        job.setOutputKeyClass(Text.class);
        job.setOutputValueClass(IntWritable.class);

        // Parse command-line arguments
        String inputPath = args[0];
        String outputPath = args[1];

        for (int i = 2; i < args.length; i++) {
            if ("-skipstopwords".equals(args[i]) && i + 1 < args.length) {
                job.getConfiguration().setBoolean("wordcount.skip.stopwords", true);
                job.addCacheFile(new Path(args[++i]).toUri());
            }
        }

        FileInputFormat.addInputPath(job, new Path(inputPath));
        FileOutputFormat.setOutputPath(job, new Path(outputPath));

        boolean success = job.waitForCompletion(true);
        System.exit(success ? 0 : 1);
    }
}
