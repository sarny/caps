package org.caps.moa;

import java.io.Serializable;

/** Past prequential scores select one class-specific vote factor for the next block. */
final class MinorityVoteCalibration implements Serializable {
    private static final long serialVersionUID = 1L;
    private static final int WINDOW = 2400;
    private static final int REFRESH = 250;
    private static final int MIN_ROWS = 1200;
    private static final double MAX_MACRO_F1_LOSS = 0.005;
    private static final double[] FACTORS = {0.6, 0.75, 0.9, 1.1, 1.25, 1.5, 1.8};

    private record Row(double[] scores, int truth, int base) implements Serializable {}
    private record Score(double macroF1, double minorityF1, double targetF1, int changed, int support) {}

    private final int classes;
    private final Ring<Row> history = new Ring<>(WINDOW);
    private int sinceRefresh;
    private int stepStart;
    private int target = -1;
    private double factor = 1;
    private long activeRefreshes;
    private long changes;

    MinorityVoteCalibration(int classes) {
        this.classes = classes;
    }

    void adjust(double[] scores, int majority) {
        if (target >= 0 && target != majority) {
            scores[target] *= factor;
        }
    }

    void observe(double[] scores, int truth, int majority, int prediction, boolean drifted) {
        int base = winner(scores, -1, 1);
        if (prediction != base) {
            changes++;
        }
        if (drifted) {
            stepStart = history.size();
            target = -1;
            factor = 1;
            sinceRefresh = 0;
            return;
        }
        if (history.add(new Row(scores, truth, base)) != null && stepStart > 0) {
            stepStart--;
        }
        if (++sinceRefresh >= REFRESH && history.size() - stepStart >= MIN_ROWS) {
            choose(majority);
            sinceRefresh = 0;
        }
    }

    private void choose(int majority) {
        int end = history.size();
        int split = stepStart + (end - stepStart) * 2 / 3;
        target = -1;
        factor = 1;
        double bestValidatedGain = 0;
        for (int c = 0; c < classes; c++) {
            if (c == majority) {
                continue;
            }
            Score training = score(stepStart, split, majority, c, 1);
            Score validation = score(split, end, majority, c, 1);
            if (training.support() < 20 || validation.support() < 10) {
                continue;
            }
            double selected = 1;
            double bestTraining = 0.002;
            for (double candidate : FACTORS) {
                Score trial = score(stepStart, split, majority, c, candidate);
                double gain = trial.minorityF1() - training.minorityF1();
                if (trial.changed() >= 5 && acceptable(trial, training) && gain > bestTraining) {
                    selected = candidate;
                    bestTraining = gain;
                }
            }
            if (selected == 1) {
                continue;
            }
            Score confirmed = score(split, end, majority, c, selected);
            double gain = confirmed.minorityF1() - validation.minorityF1();
            if (confirmed.changed() >= 3 && acceptable(confirmed, validation) && gain > bestValidatedGain) {
                bestValidatedGain = gain;
                target = c;
                factor = selected;
            }
        }
        if (target >= 0) {
            activeRefreshes++;
        }
    }

    private static boolean acceptable(Score attempt, Score baseline) {
        return attempt.targetF1() > baseline.targetF1()
                && attempt.macroF1() >= baseline.macroF1() - MAX_MACRO_F1_LOSS;
    }

    private Score score(int start, int end, int majority, int label, double scale) {
        int[] actual = new int[classes];
        int[] predicted = new int[classes];
        int[] correct = new int[classes];
        int changed = 0;
        for (int i = start; i < end; i++) {
            Row row = history.get(i);
            int prediction = scale == 1 ? row.base() : winner(row.scores(), label, scale);
            actual[row.truth()]++;
            predicted[prediction]++;
            if (row.truth() == prediction) {
                correct[prediction]++;
            }
            changed += row.base() != prediction ? 1 : 0;
        }
        double sum = 0;
        double targetF1 = 0;
        double majorityF1 = 0;
        int scored = 0;
        for (int c = 0; c < classes; c++) {
            int denominator = actual[c] + predicted[c];
            if (denominator > 0) {
                double f1 = 2.0 * correct[c] / denominator;
                sum += f1;
                scored++;
                if (c == label) {
                    targetF1 = f1;
                }
                if (c == majority) {
                    majorityF1 = f1;
                }
            }
        }
        int minorities = scored - (actual[majority] + predicted[majority] > 0 ? 1 : 0);
        return new Score(scored == 0 ? 0 : sum / scored,
                minorities == 0 ? 0 : (sum - majorityF1) / minorities, targetF1, changed, actual[label]);
    }

    private static int winner(double[] scores, int label, double scale) {
        int best = 0;
        double highest = label == 0 ? scores[0] * scale : scores[0];
        for (int c = 1; c < scores.length; c++) {
            double value = c == label ? scores[c] * scale : scores[c];
            if (value > highest) {
                best = c;
                highest = value;
            }
        }
        return best;
    }

    long changes() {
        return changes;
    }

    long activeRefreshes() {
        return activeRefreshes;
    }
}
