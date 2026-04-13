import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;
import java.net.URI;
import java.util.HashSet;
import java.util.Set;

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
 * Problem 1b: Co-occurring Word Matrix using the PAIRS approach.
 *
 * For each line in the corpus, we collect only the words that are in the
 * top-50 frequent word list (loaded from distributed cache). For each such
 * word w_i, we emit the pair (w_i, w_j) for every w_j within window distance d.
 *
 * Usage:
 *   hadoop jar pairs.jar PairsCooccurrence \
 *       <input> <output> <d> <top50words_hdfs_path> [-skipstopwords <stopwords_hdfs_path>]
 *
 * Report runtime for d = {1, 2, 3, 4}.
 */
public class PairsCooccurrence {

    // -----------------------------------------------------------------------
    // Mapper
    // -----------------------------------------------------------------------
    public static class PairsMapper
            extends Mapper<Object, Text, Text, IntWritable> {

        private static final IntWritable ONE = new IntWritable(1);
        private final Text pair = new Text();

        private int windowD = 1;
        private Set<String> top50 = new HashSet<>();
        private Set<String> stopWords = new HashSet<>();

        @Override
        public void setup(Context context) throws IOException, InterruptedException {
            Configuration conf = context.getConfiguration();
            windowD = conf.getInt("cooccurrence.window.d", 1);

            URI[] cacheFiles = context.getCacheFiles();
            if (cacheFiles != null) {
                for (URI uri : cacheFiles) {
                    Path p = new Path(uri.getPath());
                    String name = p.getName();
                    if (name.equals("top50words.txt")) {
                        loadWordSet(name, top50);
                    } else if (name.equals("stopwords.txt")) {
                        loadWordSet(name, stopWords);
                    }
                }
            }
        }

        private void loadWordSet(String fileName, Set<String> set) {
            try {
                BufferedReader br = new BufferedReader(new FileReader(fileName));
                String line;
                while ((line = br.readLine()) != null) {
                    // top50words.txt is tab-separated: word<TAB>count
                    String word = line.trim().split("\\s+")[0].toLowerCase();
                    if (!word.isEmpty()) {
                        set.add(word);
                    }
                }
                br.close();
            } catch (IOException e) {
                System.err.println("Error loading word set from " + fileName + ": "
                        + StringUtils.stringifyException(e));
            }
        }

        @Override
        public void map(Object key, Text value, Context context)
                throws IOException, InterruptedException {
            String line = value.toString().toLowerCase();
            String[] tokens = line.split("[^a-z0-9]+");

            // Keep all non-empty tokens in order (original positions)
            java.util.List<String> allWords = new java.util.ArrayList<>();
            for (String token : tokens) {
                if (!token.isEmpty()) {
                    allWords.add(token);
                }
            }

            // Window distance d is measured over ALL words in the original text.
            // Pairs are emitted only when BOTH words are in the top-50 list.
            int n = allWords.size();
            for (int i = 0; i < n; i++) {
                String wi = allWords.get(i);
                if (!top50.contains(wi)) continue;
                for (int j = Math.max(0, i - windowD);
                     j <= Math.min(n - 1, i + windowD); j++) {
                    if (i == j) continue;
                    String wj = allWords.get(j);
                    if (!top50.contains(wj)) continue;
                    pair.set(wi + "\t" + wj);
                    context.write(pair, ONE);
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Combiner / Reducer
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
        if (args.length < 4) {
            System.err.println(
                "Usage: PairsCooccurrence <input> <output> <d> <top50words_hdfs_path> "
                + "[-skipstopwords <stopwords_hdfs_path>]");
            System.exit(1);
        }

        String inputPath  = args[0];
        String outputPath = args[1];
        int d             = Integer.parseInt(args[2]);
        String top50Path  = args[3];

        Configuration conf = new Configuration();
        
        // Force local execution mode
        conf.set("fs.defaultFS", "file:///");
        conf.set("mapreduce.framework.name", "local");
        
        conf.setInt("cooccurrence.window.d", d);

        Job job = Job.getInstance(conf, "Pairs Co-occurrence d=" + d + " (Problem 1b)");
        job.setJarByClass(PairsCooccurrence.class);

        job.setMapperClass(PairsMapper.class);
        job.setCombinerClass(IntSumReducer.class);
        job.setReducerClass(IntSumReducer.class);

        job.setOutputKeyClass(Text.class);
        job.setOutputValueClass(IntWritable.class);

        // Add top50 word list to distributed cache
        job.addCacheFile(new Path(top50Path).toUri());

        // Optional stop-words cache
        for (int i = 4; i < args.length; i++) {
            if ("-skipstopwords".equals(args[i]) && i + 1 < args.length) {
                job.addCacheFile(new Path(args[++i]).toUri());
            }
        }

        FileInputFormat.addInputPath(job, new Path(inputPath));
        FileOutputFormat.setOutputPath(job, new Path(outputPath));

        System.exit(job.waitForCompletion(true) ? 0 : 1);
    }
}
