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
import org.apache.hadoop.io.MapWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.io.Writable;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.Mapper;
import org.apache.hadoop.mapreduce.Reducer;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;
import org.apache.hadoop.util.StringUtils;

/**
 * Problem 1e – Stripes approach with MAP-CLASS LEVEL local aggregation.
 *
 * The Mapper holds a nested HashMap<pivot, HashMap<neighbor, count>> as an
 * instance variable. All map() calls accumulate stripes into this structure.
 * In cleanup(), the accumulated stripes are flushed as MapWritable objects.
 *
 * This gives maximum in-mapper reduction: one MapWritable per unique pivot
 * word per mapper task goes to the shuffle phase.
 *
 * Usage:
 *   hadoop jar stripes_class_agg.jar StripesLocalAggClass \
 *       <input> <output> <d> <top50words_hdfs_path>
 */
public class StripesLocalAggClass {

    // -----------------------------------------------------------------------
    // Mapper — Map-CLASS level aggregation
    // -----------------------------------------------------------------------
    public static class StripesMapClassMapper
            extends Mapper<Object, Text, Text, MapWritable> {

        private int windowD = 1;
        private Set<String> top50 = new HashSet<>();

        /**
         * Class-level accumulator: pivot -> { neighbor -> count }
         * Persists across ALL map() calls within this task.
         */
        private final Map<String, Map<String, Integer>> stripeAcc = new HashMap<>();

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

        @Override
        public void map(Object key, Text value, Context context)
                throws IOException, InterruptedException {
            String line = value.toString().toLowerCase();
            String[] tokens = line.split("[^a-z0-9]+");

            int n = tokens.length;
            for (int i = 0; i < n; i++) {
                String wi = tokens[i];
                if (wi.isEmpty() || !top50.contains(wi)) continue;

                Map<String, Integer> stripe = stripeAcc.computeIfAbsent(
                        wi, k -> new HashMap<>());
                for (int j = Math.max(0, i - windowD);
                     j <= Math.min(n - 1, i + windowD); j++) {
                    if (i == j) continue;
                    String wj = tokens[j];
                    if (wj.isEmpty() || !top50.contains(wj)) continue;
                    stripe.merge(wj, 1, Integer::sum);
                }
            }
            // No output here — deferred to cleanup()
        }

        /** Flush all accumulated stripes once at end of mapper task. */
        @Override
        public void cleanup(Context context) throws IOException, InterruptedException {
            Text pivotKey = new Text();
            for (Map.Entry<String, Map<String, Integer>> entry : stripeAcc.entrySet()) {
                pivotKey.set(entry.getKey());
                MapWritable mw = new MapWritable();
                for (Map.Entry<String, Integer> e2 : entry.getValue().entrySet()) {
                    mw.put(new Text(e2.getKey()), new IntWritable(e2.getValue()));
                }
                context.write(pivotKey, mw);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Reducer — merges all MapWritable stripes for a pivot word
    // -----------------------------------------------------------------------
    public static class StripesReducer
            extends Reducer<Text, MapWritable, Text, Text> {

        private final Text outputValue = new Text();

        @Override
        public void reduce(Text key, Iterable<MapWritable> values, Context context)
                throws IOException, InterruptedException {
            Map<String, Integer> merged = new HashMap<>();
            for (MapWritable stripe : values) {
                for (Map.Entry<Writable, Writable> e : stripe.entrySet()) {
                    String neighbor = e.getKey().toString();
                    int count = ((IntWritable) e.getValue()).get();
                    merged.merge(neighbor, count, Integer::sum);
                }
            }
            StringBuilder sb = new StringBuilder();
            for (Map.Entry<String, Integer> e : merged.entrySet()) {
                if (sb.length() > 0) sb.append(", ");
                sb.append(e.getKey()).append(":").append(e.getValue());
            }
            outputValue.set("{" + sb + "}");
            context.write(key, outputValue);
        }
    }

    // -----------------------------------------------------------------------
    // Driver
    // -----------------------------------------------------------------------
    public static void main(String[] args) throws Exception {
        if (args.length < 4) {
            System.err.println(
                "Usage: StripesLocalAggClass <input> <output> <d> <top50words_hdfs_path>");
            System.exit(1);
        }

        Configuration conf = new Configuration();
        conf.setInt("cooccurrence.window.d", Integer.parseInt(args[2]));

        Job job = Job.getInstance(conf,
            "Stripes Map-Class Aggregation d=" + args[2] + " (Problem 1e)");
        job.setJarByClass(StripesLocalAggClass.class);

        job.setMapperClass(StripesMapClassMapper.class);
        // No external combiner — in-mapper aggregation replaces it
        job.setReducerClass(StripesReducer.class);

        job.setMapOutputKeyClass(Text.class);
        job.setMapOutputValueClass(MapWritable.class);
        job.setOutputKeyClass(Text.class);
        job.setOutputValueClass(Text.class);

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
