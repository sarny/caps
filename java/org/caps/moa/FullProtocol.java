package org.caps.moa;

import com.yahoo.labs.samoa.instances.Attribute;
import com.yahoo.labs.samoa.instances.DenseInstance;
import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.Instances;
import com.yahoo.labs.samoa.instances.InstancesHeader;
import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.BufferedWriter;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import moa.classifiers.Classifier;

/** Java test-then-train runner preserving full class scores and 500-row diagnostics. */
public final class FullProtocol {
    private FullProtocol() {}

    public static InstancesHeader header(String name, int features, int classes) {
        var attributes = new ArrayList<Attribute>(features + 1);
        for (int i = 0; i < features; i++) {
            attributes.add(new Attribute("att_" + i));
        }
        var labels = new ArrayList<String>(classes);
        for (int i = 0; i < classes; i++) {
            labels.add(Integer.toString(i));
        }
        attributes.add(new Attribute("class", labels));
        Instances schema = new Instances(name, attributes, 0);
        schema.setClassIndex(features);
        return new InstancesHeader(schema);
    }

    public static double evaluate(Classifier model, InstancesHeader header, String inputFile,
            String predictionsFile, String diagnosticsFile, int prefix, int count,
            boolean allowTrailingRows) throws IOException {
        int features = header.numAttributes() - 1;
        int classes = header.numClasses();
        long[] observed = new long[classes];
        long[] predicted = new long[classes];
        double[] scores = new double[classes];
        byte[] raw = new byte[8 * (features + 1)];
        ByteBuffer row = ByteBuffer.wrap(raw);
        int noVote = 0;
        long predictionNs = 0;
        long updateNs = 0;
        long start = System.nanoTime();
        try (var source = new DataInputStream(new BufferedInputStream(Files.newInputStream(Path.of(inputFile)), 65536));
             var out = new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(Path.of(predictionsFile)), 65536));
             BufferedWriter blocks = Files.newBufferedWriter(Path.of(diagnosticsFile))) {
            blocks.write("Block_End,Prediction_Time_s,Update_Time_s,Model_No_Vote_Fallbacks");
            for (int c = 0; c < classes; c++) {
                blocks.write(",Predicted_Class_" + c);
            }
            blocks.newLine();
            if (model instanceof CAPS caps) {
                caps.setAdaptiveReplayEnabled(false);
            }
            for (int i = 0; i < count; i++) {
                if (i == prefix && model instanceof CAPS caps) {
                    caps.setAdaptiveReplayEnabled(true);
                }
                source.readFully(raw);
                row.rewind();
                double[] values = new double[features + 1];
                for (int f = 0; f < values.length; f++) {
                    values[f] = row.getDouble();
                }
                Instance instance = new DenseInstance(1.0, values);
                instance.setDataset(header);
                int label = (int) values[features];
                if (i >= prefix) {
                    long mark = System.nanoTime();
                    instance.setMissing(header.classIndex());
                    double[] votes = model.getVotesForInstance(instance);
                    instance.setClassValue(label);
                    boolean fallback = normalize(votes, scores, observed, i);
                    int best = 0;
                    for (int c = 1; c < classes; c++) {
                        if (scores[c] > scores[best]) {
                            best = c;
                        }
                    }
                    predictionNs += System.nanoTime() - mark;
                    out.writeInt(label);
                    out.writeInt(best);
                    for (double score : scores) {
                        out.writeDouble(score);
                    }
                    predicted[best]++;
                    noVote += fallback ? 1 : 0;
                }
                long mark = System.nanoTime();
                model.trainOnInstance(instance);
                updateNs += i >= prefix ? System.nanoTime() - mark : 0;
                observed[label]++;
                int evaluated = i + 1 - prefix;
                if (evaluated > 0 && (evaluated % 500 == 0 || i + 1 == count)) {
                    blocks.write(evaluated + "," + predictionNs / 1e9 + "," + updateNs / 1e9 + "," + noVote);
                    for (int c = 0; c < classes; c++) {
                        blocks.write("," + predicted[c]);
                        predicted[c] = 0;
                    }
                    blocks.newLine();
                    predictionNs = updateNs = 0;
                    noVote = 0;
                }
            }
            if (!allowTrailingRows && source.read() != -1) {
                throw new IOException("Unexpected trailing stream rows");
            }
        }
        return (System.nanoTime() - start) / 1e9;
    }

    private static boolean normalize(double[] votes, double[] scores, long[] observed, int seen) {
        double sum = 0;
        for (double vote : votes) {
            sum += vote;
        }
        // Match CapyMOA's MOAClassifier: unavailable, nonfinite or zero
        // total votes activate the existing empirical-prior fallback.
        boolean usable = Double.isFinite(sum) && sum > 0;
        for (int c = 0; c < scores.length; c++) {
            scores[c] = usable ? (c < votes.length ? votes[c] / sum : 0)
                    : seen > 0 ? (double) observed[c] / seen : 1.0 / scores.length;
        }
        return !usable;
    }
}
