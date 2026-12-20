package org.caps.moa;

import java.io.Serializable;

/** Compare two prequential predictions on the same labels. */
final class PairedF1Evidence implements Serializable {
    private static final long serialVersionUID = 1L;
    private static final double MAX_MACRO_LOSS = 0.005;
    private final int[] support;
    private final int[] baseline;
    private final int[] baselineHits;
    private final int[] candidate;
    private final int[] candidateHits;
    private int rows;
    private int changes;

    PairedF1Evidence(int classes) {
        support = new int[classes];
        baseline = new int[classes];
        baselineHits = new int[classes];
        candidate = new int[classes];
        candidateHits = new int[classes];
    }

    void observe(int truth, int incumbent, int alternative) {
        support[truth]++;
        baseline[incumbent]++;
        candidate[alternative]++;
        baselineHits[truth] += truth == incumbent ? 1 : 0;
        candidateHits[truth] += truth == alternative ? 1 : 0;
        rows++;
        changes += incumbent == alternative ? 0 : 1;
    }

    boolean improves(int majority, int minClassSupport, boolean prioritizeMinority) {
        if (changes < 5) {
            return false;
        }
        double totalGain = 0;
        double minorityGain = 0;
        int scored = 0;
        int minorities = 0;
        boolean supportedGain = false;
        for (int c = 0; c < support.length; c++) {
            if (support[c] + baseline[c] + candidate[c] == 0) {
                continue;
            }
            double gain = f1(candidateHits[c], support[c] + candidate[c])
                    - f1(baselineHits[c], support[c] + baseline[c]);
            totalGain += gain;
            scored++;
            if (c != majority) {
                minorityGain += gain;
                minorities++;
                supportedGain |= support[c] >= minClassSupport && gain > 0;
            }
        }
        double macroGain = totalGain / scored;
        boolean preservesMinority = minorities > 0 && minorityGain >= -1e-12;
        boolean improvesMinority = supportedGain && minorityGain > 0.001 * minorities;
        if (prioritizeMinority) {
            return improvesMinority && macroGain >= -MAX_MACRO_LOSS;
        }
        return (improvesMinority && macroGain >= -MAX_MACRO_LOSS)
                || (preservesMinority && macroGain > 0.001);
    }

    boolean nearBalancedBinary() {
        return support.length == 2 && rows > 0 && Math.abs(support[0] - support[1]) <= 0.1 * rows;
    }

    boolean improvesBalancedBinary() {
        if (changes < 5 || !nearBalancedBinary()) {
            return false;
        }
        double sum = 0;
        for (int c = 0; c < support.length; c++) {
            if (baselineHits[c] - candidateHits[c] > 0.02 * support[c]) {
                return false;
            }
            sum += f1(candidateHits[c], support[c] + candidate[c])
                    - f1(baselineHits[c], support[c] + baseline[c]);
        }
        return sum / support.length > 0.001;
    }

    private static double f1(int correct, int denominator) {
        return denominator == 0 ? 0 : 2.0 * correct / denominator;
    }

    int rows() {
        return rows;
    }
}
