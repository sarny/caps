package org.caps.moa;

import java.io.Serializable;

/** Paired prequential evidence for replacing a subset of active experts. */
final class BackgroundExpertEvaluation implements Serializable {
    private static final long serialVersionUID = 1L;
    static final int MIN_ROWS = 1000;
    static final int MAX_ROWS = 2000;
    static final int MIN_TARGET_SUPPORT = 30;
    private final int target;
    private final int[] support;
    private final int[] predictions;
    private final int[] correct;
    private final int[] candidatePredictions;
    private final int[] candidateCorrect;
    private int rows;

    BackgroundExpertEvaluation(int classes, int target) {
        this.target = target;
        support = new int[classes];
        predictions = new int[classes];
        correct = new int[classes];
        candidatePredictions = new int[classes];
        candidateCorrect = new int[classes];
    }

    void observe(int truth, int baseline, int replacement) {
        rows++;
        support[truth]++;
        predictions[baseline]++;
        candidatePredictions[replacement]++;
        if (truth == baseline) {
            correct[truth]++;
        }
        if (truth == replacement) {
            candidateCorrect[truth]++;
        }
    }

    boolean ready() {
        return rows >= MIN_ROWS && support[target] >= MIN_TARGET_SUPPORT;
    }

    boolean expired() {
        return rows >= MAX_ROWS;
    }

    boolean improves() {
        return improves(false);
    }

    private boolean improves(boolean useTargetF1) {
        boolean improvesTarget = useTargetF1
                ? gained() >= 0 && targetF1Gain() > 1e-12
                : gained() > 0;
        return ready() && improvesTarget && candidateF1() >= macroF1(predictions, correct) - 1e-12;
    }

    private double targetF1Gain() {
        if (support[target] == 0) {
            return 0.0;
        }
        return 2.0 * candidateCorrect[target] / (support[target] + candidatePredictions[target])
                - 2.0 * correct[target] / (support[target] + predictions[target]);
    }

    private double candidateF1() {
        return macroF1(candidatePredictions, candidateCorrect);
    }

    private int gained() {
        return candidateCorrect[target] - correct[target];
    }

    static int bestMask(BackgroundExpertEvaluation[] options, int eligible) {
        return bestMask(options, eligible, false);
    }

    static int bestMask(BackgroundExpertEvaluation[] options, int eligible, boolean useTargetF1) {
        int best = 0;
        for (int mask = 1; mask < options.length; mask++) {
            if ((mask & eligible) != mask || !options[mask].improves(useTargetF1)) {
                continue;
            }
            if (best == 0 || preferred(options, mask, best, useTargetF1)) {
                best = mask;
            }
        }
        return best;
    }

    private static boolean preferred(BackgroundExpertEvaluation[] options, int candidate, int current,
            boolean useTargetF1) {
        var proposed = options[candidate];
        var incumbent = options[current];
        double gain = useTargetF1 ? proposed.targetF1Gain() - incumbent.targetF1Gain()
                : proposed.gained() - incumbent.gained();
        if (Math.abs(gain) > 1e-12) {
            return gain > 0;
        }
        double quality = options[candidate].candidateF1() - options[current].candidateF1();
        return Math.abs(quality) > 1e-12 ? quality > 0
                : Integer.bitCount(candidate) < Integer.bitCount(current);
    }

    private double macroF1(int[] predicted, int[] hits) {
        int classes = 0;
        double sum = 0;
        for (int c = 0; c < support.length; c++) {
            int denominator = support[c] + predicted[c];
            if (denominator > 0) {
                classes++;
                sum += 2.0 * hits[c] / denominator;
            }
        }
        return sum / classes;
    }
}
