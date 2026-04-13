import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;
import java.net.URI;
import java.util.HashSet;
import java.util.Set;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.MapWritable;
import org.apache.hadoop.io.IntWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.io.Writable;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.Mapper;
import org.apache.hadoop.mapreduce.Reducer;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;
import org.apache.hadoop.util.StringUtils;

/**
 * Problem 1c: Co-occurring Word Matrix using the STRIPES approach.
 *
 * For each pivot word w_i (from top-50 list), build a stripe:
 *   w_i -> { w_j: count, ... }  for all w_j within window distance d.
 *
 * Uses Hadoop's MapWritable as the stripe value type.
 *
 * Usage:
 *   hadoop jar stripes.jar StripesCooccurrence \
 *       <input> <output> <d> <top50words_hdfs_path>
 *
 * Report runtime for d = {1, 2, 3, 4}.
 */
public class StripesCooccurrence {

    // -----------------------------------------------------------------------
    // Mapper
    // -----------------------------------------------------------------------
    public static class StripesMapper
            extends Mapper<Object, Text, Text, MapWritable> {

        private int windowD = 1;
        private Set<String> top50 = new HashSet<>();
        private final Text pivotKey = new Text();

        @Override
        public void setup(Context context) throws IOException, InterruptedException {
            Configuration conf = context.getConfiguration();
            windowD = conf.getInt("cooccurrence.window.d", 1);

            // URI[] cacheFiles = 
            URI[] cacheFiles = context.getCacheFiles();
            if (cacheFiles != null) {
                for (URI uri : cacheFiles) {
                    Path p = new Path(uri.getPath());
                    String name = p.getName();
                    if (name.equals("top50words.txt")) {
                        loadWordSet(name, top50);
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

        @Override
        public void map(Object key, Text value, Context context)
                throws IOException, InterruptedException {
            String line = value.toString().toLowerCase();
            String[] tokens = line.split("[^a-z0-9]+");

            int n = tokens.length;
            for (int i = 0; i < n; i++) {
                String wi = tokens[i];
                // Only process pivot words that are in the top 50
                if (wi.isEmpty() || !top50.contains(wi)) continue;

                // Build stripe for wi
                MapWritable stripe = new MapWritable();
                for (int j = Math.max(0, i - windowD);
                     j <= Math.min(n - 1, i + windowD); j++) {
                    if (i == j) continue;
                    
                    String wj = tokens[j];
                    // Only count target words that are in the top 50
                    if (wj.isEmpty() || !top50.contains(wj)) continue;

                    Text wjKey = new Text(wj);
                    Writable countWritable = stripe.get(wjKey);
                    int count = (countWritable == null) ? 0 : ((IntWritable) countWritable).get();
                    stripe.put(wjKey, new IntWritable(count + 1));
                }
                
                if (!stripe.isEmpty()) {
                    pivotKey.set(wi);
                    context.write(pivotKey, stripe);
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Combiner — merges stripes locally before shuffle
    // -----------------------------------------------------------------------
    public static class StripesCombiner
            extends Reducer<Text, MapWritable, Text, MapWritable> {

        @Override
        public void reduce(Text key, Iterable<MapWritable> values, Context context)
                throws IOException, InterruptedException {
            MapWritable merged = new MapWritable();
            for (MapWritable stripe : values) {
                mergeInto(merged, stripe);
            }
            context.write(key, merged);
        }

        static void mergeInto(MapWritable target, MapWritable source) {
            for (java.util.Map.Entry<Writable, Writable> entry : source.entrySet()) {
                Text wj = (Text) entry.getKey();
                int srcCount = ((IntWritable) entry.getValue()).get();
                
                Writable tgtWritable = target.get(wj);
                int tgtCount = (tgtWritable == null) ? 0 : ((IntWritable) tgtWritable).get();
                
                target.put(new Text(wj), new IntWritable(tgtCount + srcCount));
            }
        }
    }

    // -----------------------------------------------------------------------
    // Reducer — merges all stripes for a pivot word
    // -----------------------------------------------------------------------
    public static class StripesReducer
            extends Reducer<Text, MapWritable, Text, Text> {

        private final Text outputValue = new Text();

        @Override
        public void reduce(Text key, Iterable<MapWritable> values, Context context)
                throws IOException, InterruptedException {
            MapWritable merged = new MapWritable();
            for (MapWritable stripe : values) {
                StripesCombiner.mergeInto(merged, stripe);
            }
            // Serialise the merged stripe as a human-readable string
            StringBuilder sb = new StringBuilder();
            for (java.util.Map.Entry<Writable, Writable> entry : merged.entrySet()) {
                if (sb.length() > 0) sb.append(", ");
                sb.append(entry.getKey().toString())
                  .append(":")
                  .append(entry.getValue().toString());
            }
            outputValue.set("{" + sb.toString() + "}");
            context.write(key, outputValue);
        }
    }

    // -----------------------------------------------------------------------
    // Driver
    // -----------------------------------------------------------------------
    public static void main(String[] args) throws Exception {
        if (args.length < 4) {
            System.err.println(
                "Usage: StripesCooccurrence <input> <output> <d> <top50words_hdfs_path>");
            System.exit(1);
        }

        String inputPath  = args[0];
        String outputPath = args[1];
        int d             = Integer.parseInt(args[2]);
        String top50Path  = args[3];

        Configuration conf = new Configuration();
        conf.setInt("cooccurrence.window.d", d);

        Job job = Job.getInstance(conf, "Stripes Co-occurrence d=" + d + " (Problem 1c)");
        job.setJarByClass(StripesCooccurrence.class);

        job.setMapperClass(StripesMapper.class);
        job.setCombinerClass(StripesCombiner.class);
        job.setReducerClass(StripesReducer.class);

        // Map output types
        job.setMapOutputKeyClass(Text.class);
        job.setMapOutputValueClass(MapWritable.class);

        // Final output types
        job.setOutputKeyClass(Text.class);
        job.setOutputValueClass(Text.class);

        job.addCacheFile(new Path(top50Path).toUri());

        FileInputFormat.addInputPath(job, new Path(inputPath));
        FileOutputFormat.setOutputPath(job, new Path(outputPath));

        long startTime = System.currentTimeMillis();
        boolean success = job.waitForCompletion(true);
        long endTime = System.currentTimeMillis();
        
        if (success) {
            System.out.println("====================================================");
            System.out.println("JOB COMPLETED SUCCESSFULLY");
            System.out.println("Total runtime for d=" + d + ": " + (endTime - startTime) + " ms (" + (endTime - startTime) / 1000.0 + " seconds)");
            System.out.println("====================================================");
        }

        System.exit(success ? 0 : 1);
    }
}
