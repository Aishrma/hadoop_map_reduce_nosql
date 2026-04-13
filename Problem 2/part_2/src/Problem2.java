import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.File;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.IOException;
import java.io.InputStreamReader;
import java.net.URI;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.FileStatus;
import org.apache.hadoop.fs.FileSystem;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.IntWritable;
import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.MapWritable;
import org.apache.hadoop.io.NullWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.io.Writable;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.Mapper;
import org.apache.hadoop.mapreduce.Reducer;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.input.FileSplit;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;
import org.apache.hadoop.mapreduce.lib.output.TextOutputFormat;

import opennlp.tools.stemmer.PorterStemmer;

public class Problem2 {

    // --- JOB 1: Document Frequency ---

    public static class DFMapper extends Mapper<LongWritable, Text, Text, Text> {
        private Set<String> stopwords = new HashSet<>();
        private PorterStemmer stemmer;
        private Text wordText = new Text();
        private Text docIdText = new Text();
        private String docId;

        @Override
        protected void setup(Context context) throws IOException, InterruptedException {
            stemmer = new PorterStemmer();
            URI[] cacheFiles = context.getCacheFiles();
            if (cacheFiles != null && cacheFiles.length > 0) {
                // Find stopwords file
                for (URI uri : cacheFiles) {
                    if (uri.toString().contains("stopwords.txt")) {
                        loadStopWords(new File(uri.getPath()).getName());
                    }
                }
            }
        }

        private void loadStopWords(String fileName) {
            try (BufferedReader br = new BufferedReader(new FileReader(fileName))) {
                String line;
                while ((line = br.readLine()) != null) {
                    stopwords.add(line.trim().toLowerCase());
                }
            } catch (IOException e) {
                e.printStackTrace();
            }
        }

        @Override
        public void map(LongWritable key, Text value, Context context) throws IOException, InterruptedException {
            FileSplit fileSplit = (FileSplit) context.getInputSplit();
            docId = fileSplit.getPath().getName();
            docIdText.set(docId);

            String line = value.toString();
            String[] tokens = line.split("[^a-zA-Z]+"); // tokenizing

            for (String token : tokens) {
                token = token.toLowerCase();
                if (token.length() > 0 && !stopwords.contains(token)) {
                    String stemmed = stemmer.stem(token);
                    wordText.set(stemmed);
                    context.write(wordText, docIdText);
                }
            }
        }
    }

    public static class DFReducer extends Reducer<Text, Text, Text, IntWritable> {
        private IntWritable dfWritable = new IntWritable();

        @Override
        public void reduce(Text key, Iterable<Text> values, Context context) throws IOException, InterruptedException {
            Set<String> uniqueDocs = new HashSet<>();
            for (Text val : values) {
                uniqueDocs.add(val.toString());
            }
            dfWritable.set(uniqueDocs.size());
            context.write(key, dfWritable);
        }
    }

    // --- JOB 2: TF-IDF (Stripes) ---

    public static class TFIDFMapper extends Mapper<LongWritable, Text, Text, MapWritable> {
        private Map<String, Integer> top100DFs = new HashMap<>();
        private Set<String> stopwords = new HashSet<>();
        private PorterStemmer stemmer;
        private MapWritable stripe;
        private String currentDocId = null;

        @Override
        protected void setup(Context context) throws IOException, InterruptedException {
            stemmer = new PorterStemmer();
            stripe = new MapWritable();
            URI[] cacheFiles = context.getCacheFiles();
            if (cacheFiles != null) {
                for (URI uri : cacheFiles) {
                    String path = uri.toString();
                    if (path.contains("top100.tsv")) {
                        loadTop100(new File(uri.getPath()).getName());
                    } else if (path.contains("stopwords.txt")) {
                        loadStopWords(new File(uri.getPath()).getName());
                    }
                }
            }
        }

        private void loadTop100(String fileName) {
            try (BufferedReader br = new BufferedReader(new FileReader(fileName))) {
                String line;
                while ((line = br.readLine()) != null) {
                    String[] parts = line.split("\t");
                    if (parts.length == 2) {
                        top100DFs.put(parts[0], Integer.parseInt(parts[1]));
                    }
                }
            } catch (IOException e) {
                e.printStackTrace();
            }
        }

        private void loadStopWords(String fileName) {
            try (BufferedReader br = new BufferedReader(new FileReader(fileName))) {
                String line;
                while ((line = br.readLine()) != null) {
                    stopwords.add(line.trim().toLowerCase());
                }
            } catch (IOException e) {
                e.printStackTrace();
            }
        }

        @Override
        public void map(LongWritable key, Text value, Context context) throws IOException, InterruptedException {
            FileSplit fileSplit = (FileSplit) context.getInputSplit();
            String docId = fileSplit.getPath().getName();
            
            if (currentDocId == null) {
                currentDocId = docId;
            } else if (!currentDocId.equals(docId)) {
                // Should not happen as a task handles one split from one file, but just in case
                context.write(new Text(currentDocId), stripe);
                stripe = new MapWritable();
                currentDocId = docId;
            }

            String line = value.toString();
            String[] tokens = line.split("[^a-zA-Z]+");

            for (String token : tokens) {
                token = token.toLowerCase();
                if (token.length() > 0 && !stopwords.contains(token)) { // can be changed
                    String stemmed = stemmer.stem(token);
                    if (top100DFs.containsKey(stemmed)) {
                        Text termText = new Text(stemmed);
                        if (stripe.containsKey(termText)) {
                            IntWritable count = (IntWritable) stripe.get(termText);
                            count.set(count.get() + 1);
                        } else {
                            stripe.put(termText, new IntWritable(1));
                        }
                    }
                }
            }
        }

        @Override
        protected void cleanup(Context context) throws IOException, InterruptedException {
            if (currentDocId != null && !stripe.isEmpty()) {
                context.write(new Text(currentDocId), stripe);
            }
        }
    }

    public static class TFIDFReducer extends Reducer<Text, MapWritable, NullWritable, Text> {
        private Map<String, Integer> top100DFs = new HashMap<>();
        private Text outText = new Text();

        @Override
        protected void setup(Context context) throws IOException, InterruptedException {
            URI[] cacheFiles = context.getCacheFiles();
            if (cacheFiles != null) {
                for (URI uri : cacheFiles) {
                    if (uri.toString().contains("top100.tsv")) {
                        loadTop100(new File(uri.getPath()).getName());
                    }
                }
            }
        }

        private void loadTop100(String fileName) {
            try (BufferedReader br = new BufferedReader(new FileReader(fileName))) {
                String line;
                while ((line = br.readLine()) != null) {
                    String[] parts = line.split("\t");
                    if (parts.length == 2) {
                        top100DFs.put(parts[0], Integer.parseInt(parts[1]));
                    }
                }
            } catch (IOException e) {
                e.printStackTrace();
            }
        }

        @Override
        public void reduce(Text key, Iterable<MapWritable> values, Context context) throws IOException, InterruptedException {
            // Aggregate stripes (in case of multiple mappers for the same document split)
            Map<String, Integer> combinedStripe = new HashMap<>();
            for (MapWritable stripe : values) {
                for (Map.Entry<Writable, Writable> entry : stripe.entrySet()) {
                    String term = entry.getKey().toString();
                    int count = ((IntWritable) entry.getValue()).get();
                    combinedStripe.put(term, combinedStripe.getOrDefault(term, 0) + count);
                }
            }

            // Calculate TF-IDF
            String docId = key.toString();
            for (Map.Entry<String, Integer> entry : combinedStripe.entrySet()) {
                String term = entry.getKey();
                int tf = entry.getValue();
                int df = top100DFs.getOrDefault(term, 0);

                if (df > 0) {
                    // SCORE = TF * log(10000/DF + 1)
                    double score = tf * Math.log(10000.0 / df + 1.0);
                    // Schema: ID <tab> TERM <tab> SCORE
                    String output = docId + "\t" + term + "\t" + score;
                    outText.set(output);
                    context.write(NullWritable.get(), outText);
                }
            }
        }
    }

    // --- MAIN ---
    public static void main(String[] args) throws Exception {
        if (args.length < 4) {
            System.err.println("Usage: Problem2 <input_docs_dir> <df_output_dir> <tfidf_output_dir> <stopwords.txt path>");
            System.exit(1);
        }

        String inputDir = args[0];
        String dfOutputDir = args[1];
        String tfidfOutputDir = args[2];
        String stopwordsPath = args[3];

        Configuration conf = new Configuration();
        
        // JOB 1
        Job job1 = Job.getInstance(conf, "Calculate Document Frequency");
        job1.setJarByClass(Problem2.class);
        job1.setMapperClass(DFMapper.class);
        job1.setReducerClass(DFReducer.class);

        job1.setMapOutputKeyClass(Text.class);
        job1.setMapOutputValueClass(Text.class);
        job1.setOutputKeyClass(Text.class);
        job1.setOutputValueClass(IntWritable.class);
        
        job1.addCacheFile(new URI(stopwordsPath + "#stopwords.txt"));

        FileInputFormat.addInputPath(job1, new Path(inputDir));
        FileOutputFormat.setOutputPath(job1, new Path(dfOutputDir));

        boolean job1Success = job1.waitForCompletion(true);
        if (!job1Success) {
            System.exit(1);
        }

        // POST-PROCESSING: Extract top 100 DF
        extractTop100DF(conf, dfOutputDir, "top100.tsv");

        // JOB 2
        Job job2 = Job.getInstance(conf, "Calculate TF-IDF Stripes");
        job2.setJarByClass(Problem2.class);
        job2.setMapperClass(TFIDFMapper.class);
        job2.setReducerClass(TFIDFReducer.class);

        job2.setMapOutputKeyClass(Text.class);
        job2.setMapOutputValueClass(MapWritable.class);
        job2.setOutputKeyClass(NullWritable.class);
        job2.setOutputValueClass(Text.class);

        // Cache files
        job2.addCacheFile(new URI(stopwordsPath + "#stopwords.txt"));
        job2.addCacheFile(new URI("file://" + new File("top100.tsv").getAbsolutePath() + "#top100.tsv"));

        FileInputFormat.addInputPath(job2, new Path(inputDir));
        FileOutputFormat.setOutputPath(job2, new Path(tfidfOutputDir));

        boolean job2Success = job2.waitForCompletion(true);
        System.exit(job2Success ? 0 : 1);
    }

    private static void extractTop100DF(Configuration conf, String dfOutputDir, String top100File) throws Exception {
        FileSystem fs = FileSystem.get(conf);
        FileStatus[] status = fs.listStatus(new Path(dfOutputDir));
        
        List<Map.Entry<String, Integer>> dfList = new ArrayList<>();

        for (FileStatus fileStat : status) {
            if (fileStat.getPath().getName().startsWith("part-r-")) {
                try (BufferedReader br = new BufferedReader(new InputStreamReader(fs.open(fileStat.getPath())))) {
                    String line;
                    while ((line = br.readLine()) != null) {
                        String[] parts = line.split("\t");
                        if (parts.length == 2) {
                            dfList.add(new java.util.AbstractMap.SimpleEntry<>(parts[0], Integer.parseInt(parts[1])));
                        }
                    }
                }
            }
        }

        dfList.sort((e1, e2) -> e2.getValue().compareTo(e1.getValue()));

        try (BufferedWriter bw = new BufferedWriter(new FileWriter(top100File))) {
            int count = 0;
            for (Map.Entry<String, Integer> entry : dfList) {
                if (count >= 100) break;
                bw.write(entry.getKey() + "\t" + entry.getValue());
                bw.newLine();
                count++;
            }
        }
    }
}