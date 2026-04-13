import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;
import java.net.URI;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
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
 * Problem 1e – Pairs approach with MAP-FUNCTION LEVEL local aggregation.
 *
 * Each individual map() call aggregates pair counts within that single input
 * record (line) using a local HashMap, then emits once per unique pair
 * identified in that line. The HashMap is re-created for each map() call.
 *
 * This is a finer-grained aggregation than Map-Class level (which accumulates
 * across all map() calls), but still reduces output compared to emitting ONE
 * for every pair occurrence naively.
 *
 * Usage:
 *   hadoop jar pairs_fn_agg.jar PairsLocalAggFunction \
 *       <input> <output> <d> <top50words_hdfs_path>
 */
public class PairsLocalAggFunction {

    // -----------------------------------------------------------------------
    // Mapper — Map-FUNCTION level aggregation
    // -----------------------------------------------------------------------
    public static class PairsMapFnMapper
            extends Mapper<Object, Text, Text, IntWritable> {

        private int windowD = 1;
        private Set<String> top50 = new HashSet<>();
        private final Text outKey = new Text();
        private final IntWritable outVal = new IntWritable();

        @Override
        public void setup(Context context) throws IOException, InterruptedException {
            Configuration conf = context.getConfiguration();
            windowD = conf.getInt("cooccurrence.window.d", 1);

            URI[] cacheFiles = Job.getInstance(conf).getCacheFiles();
            if (cacheFiles != null) {
                for (URI uri : cacheFiles) {
                    Path p = new Path(uri.getPath());
                    if (p.getName().equals("top50words.txt")) {
                        loadWordSet(p.getName(), top50);
                    }
                }
            }
        }

        private void loadWordSet(String fileName, Set<String> set) {
            try (BufferedReader br = new BufferedReader(new FileReader(fileName))) {
                String line;
                while ((line = br.readLine()) != null) {
                    String word = line.trim().split("\\s+")[0].toLowerCase();
                    if (!word.isEmpty()) set.add(word);
                }
            } catch (IOException e) {
                System.err.println("Error loading word set: "
                        + StringUtils.stringifyException(e));
            }
        }

        /**
         * Aggregation happens locally within this single map() call.
         * A fresh HashMap is created for each input record (line).
         */
        @Override
        public void map(Object key, Text value, Context context)
                throws IOException, InterruptedException {
            String line = value.toString().toLowerCase();
            String[] tokens = line.split("[^a-z0-9]+");

            // Local accumulator for THIS line only
            Map<String, Integer> localCounts = new HashMap<>();

            int n = tokens.length;
            for (int i = 0; i < n; i++) {
                String wi = tokens[i];
                if (wi.isEmpty() || !top50.contains(wi)) continue;

                for (int j = Math.max(0, i - windowD);
                     j <= Math.min(n - 1, i + windowD); j++) {
                    if (i == j) continue;
                    String wj = tokens[j];
                    if (wj.isEmpty() || !top50.contains(wj)) continue;

                    String pairKey = wi + "\t" + wj;
                    localCounts.merge(pairKey, 1, Integer::sum);
                }
            }

            // Emit aggregated counts for this line
            for (Map.Entry<String, Integer> entry : localCounts.entrySet()) {
                outKey.set(entry.getKey());
                outVal.set(entry.getValue());
                context.write(outKey, outVal);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Reducer
    // -----------------------------------------------------------------------
    public static class IntSumReducer
            extends Reducer<Text, IntWritable, Text, IntWritable> {

        private final IntWritable result = new IntWritable();

        @Override
        public void reduce(Text key, Iterable<IntWritable> values, Context context)
                throws IOException, InterruptedException {
            int sum = 0;
            for (IntWritable val : values) sum += val.get();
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
                "Usage: PairsLocalAggFunction <input> <output> <d> <top50words_hdfs_path>");
            System.exit(1);
        }

        Configuration conf = new Configuration();
        conf.setInt("cooccurrence.window.d", Integer.parseInt(args[2]));

        Job job = Job.getInstance(conf,
            "Pairs Map-Function Aggregation d=" + args[2] + " (Problem 1e)");
        job.setJarByClass(PairsLocalAggFunction.class);

        job.setMapperClass(PairsMapFnMapper.class);
        // No external combiner class; aggregation is inside map()
        job.setReducerClass(IntSumReducer.class);

        job.setOutputKeyClass(Text.class);
        job.setOutputValueClass(IntWritable.class);

        job.addCacheFile(new Path(args[3]).toUri());

        FileInputFormat.addInputPath(job, new Path(args[0]));
        FileOutputFormat.setOutputPath(job, new Path(args[1]));

        long startTime = System.currentTimeMillis();
        boolean success = job.waitForCompletion(true);
        long endTime = System.currentTimeMillis();
        
        if (success) {
            System.out.println("====================================================");
            System.out.println("Total runtime for d=" + args[2] + ": " + (endTime - startTime) + " ms (" + (endTime - startTime) / 1000.0 + " seconds)");
            System.out.println("====================================================");
        }

        System.exit(success ? 0 : 1);
    }
}
