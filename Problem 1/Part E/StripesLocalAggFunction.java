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
 * Problem 1e – Stripes approach with MAP-FUNCTION LEVEL local aggregation.
 *
 * Each individual map() call aggregates stripe counts for the words within
 * a single input record (line). A local HashMap<pivot, HashMap<neighbor, count>>
 * is created fresh per map() invocation and emitted at the end of that call.
 *
 * Compared to StripesLocalAggClass, aggregation is per-line (not per-mapper-task).
 * Compared to basic StripesCooccurrence (no in-mapper aggregation + external combiner),
 * this avoids creating redundant MapWritable objects for each (wi, wj) pair
 * encountered multiple times in the same line.
 *
 * Usage:
 *   hadoop jar stripes_fn_agg.jar StripesLocalAggFunction \
 *       <input> <output> <d> <top50words_hdfs_path>
 */
public class StripesLocalAggFunction {

    // -----------------------------------------------------------------------
    // Mapper — Map-FUNCTION level aggregation
    // -----------------------------------------------------------------------
    public static class StripesMapFnMapper
            extends Mapper<Object, Text, Text, MapWritable> {

        private int windowD = 1;
        private Set<String> top50 = new HashSet<>();
        private final Text pivotKey = new Text();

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
         * Local aggregation within this single map() invocation.
         * One MapWritable emitted per unique pivot word found in this line.
         */
        @Override
        public void map(Object key, Text value, Context context)
                throws IOException, InterruptedException {
            String line = value.toString().toLowerCase();
            String[] tokens = line.split("[^a-z0-9]+");

            // Local accumulator — reset for every line
            Map<String, Map<String, Integer>> localStripes = new HashMap<>();

            int n = tokens.length;
            for (int i = 0; i < n; i++) {
                String wi = tokens[i];
                if (wi.isEmpty() || !top50.contains(wi)) continue;

                Map<String, Integer> stripe = localStripes.computeIfAbsent(
                        wi, k -> new HashMap<>());
                for (int j = Math.max(0, i - windowD);
                     j <= Math.min(n - 1, i + windowD); j++) {
                    if (i == j) continue;
                    String wj = tokens[j];
                    if (wj.isEmpty() || !top50.contains(wj)) continue;
                    stripe.merge(wj, 1, Integer::sum);
                }
            }

            // Emit one MapWritable per pivot word for this line
            for (Map.Entry<String, Map<String, Integer>> entry : localStripes.entrySet()) {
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
    // Combiner — merge stripes locally after map-function aggregation
    // -----------------------------------------------------------------------
    public static class StripesCombiner
            extends Reducer<Text, MapWritable, Text, MapWritable> {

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
            MapWritable result = new MapWritable();
            for (Map.Entry<String, Integer> e : merged.entrySet()) {
                result.put(new Text(e.getKey()), new IntWritable(e.getValue()));
            }
            context.write(key, result);
        }
    }

    // -----------------------------------------------------------------------
    // Reducer — final merge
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
                "Usage: StripesLocalAggFunction <input> <output> <d> <top50words_hdfs_path>");
            System.exit(1);
        }

        Configuration conf = new Configuration();
        conf.setInt("cooccurrence.window.d", Integer.parseInt(args[2]));

        Job job = Job.getInstance(conf,
            "Stripes Map-Function Aggregation d=" + args[2] + " (Problem 1e)");
        job.setJarByClass(StripesLocalAggFunction.class);

        job.setMapperClass(StripesMapFnMapper.class);
        job.setCombinerClass(StripesCombiner.class);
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
