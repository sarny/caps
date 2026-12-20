package org.caps.moa;

import java.io.Serializable;

/** Sliding unweighted confusion marginals for the ROSE Kappa × accuracy vote. */
final class RoseVoteQuality implements Serializable {
    private static final long serialVersionUID = 1L;
    static final int WINDOW = 1000;

    private final int[] truths = new int[WINDOW];
    private final int[] predictions = new int[WINDOW];
    private final int[] actual;
    private final int[] predicted;
    private int size;
    private int position;
    private int correct;

    RoseVoteQuality(int classes) {
        actual = new int[classes];
        predicted = new int[classes];
    }

    void observe(int truth, int prediction) {
        if (size == WINDOW) {
            int oldTruth = truths[position];
            int oldPrediction = predictions[position];
            actual[oldTruth]--;
            predicted[oldPrediction]--;
            correct -= oldTruth == oldPrediction ? 1 : 0;
        } else {
            size++;
        }
        actual[truth]++;
        predicted[prediction]++;
        correct += truth == prediction ? 1 : 0;
        truths[position] = truth;
        predictions[position] = prediction;
        position = (position + 1) % WINDOW;
    }

    double weight() {
        if (size == 0) {
            return 0;
        }
        int expected = 0;
        for (int c = 0; c < actual.length; c++) {
            expected += actual[c] * predicted[c];
        }
        int denominator = size * size - expected;
        double kappa = denominator == 0 ? 1.0 : (double) (size * correct - expected) / denominator;
        return kappa > 0 ? kappa * ((double) correct / size) : 0;
    }
}
