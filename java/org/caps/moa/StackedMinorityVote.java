package org.caps.moa;

import java.io.Serializable;
import java.util.Arrays;

/** Online softmax correction of the ensemble vote with a paired prequential gate. */
final class StackedMinorityVote implements Serializable {
    private static final long serialVersionUID = 1L;
    private static final int WINDOW = 2400;
    private static final int REFRESH = 200;
    private static final double MAX_MACRO_F1_LOSS = 0.005;
    private static final double CORRECTION_SHARE = 0.5;
    private static final double LEARNING_RATE = 0.025;

    private record Row(int truth, int base, int alternative) implements Serializable {}
    private record Metric(double macro, double minority, int changed, int minoritySupport) {}

    private final double[][] coefficients;
    private final Ring<Row> evidence = new Ring<>(WINDOW);
    private int sinceRefresh;
    private int preDriftRows;
    private boolean enabled;
    private long activeRefreshes;
    private long changes;

    StackedMinorityVote(int classes) {
        coefficients = new double[classes][classes + 1];
    }

    double[] votes(double[] scores) {
        if (!enabled) {
            return scores;
        }
        return blend(scores, posterior(inputs(scores)));
    }

    void observe(double[] scores, int truth, int majority, int[] counts, boolean drifted) {
        if (drifted) {
            for (double[] row : coefficients) {
                Arrays.fill(row, 0);
            }
            preDriftRows = evidence.size();
            sinceRefresh = 0;
            enabled = false;
            return;
        }
        double[] x = inputs(scores);
        double[] probabilities = posterior(x);
        int base = winner(scores);
        int alternative = winner(blend(scores, probabilities));
        if (enabled && base != alternative) {
            changes++;
        }
        if (evidence.add(new Row(truth, base, alternative)) != null && preDriftRows > 0) {
            preDriftRows--;
        }
        if (++sinceRefresh >= REFRESH && evidence.size() - preDriftRows >= 1200) {
            int end = evidence.size();
            int split = preDriftRows + (end - preDriftRows) * 2 / 3;
            enabled = acceptable(preDriftRows, split, majority) && acceptable(split, end, majority);
            activeRefreshes += enabled ? 1 : 0;
            sinceRefresh = 0;
        }

        // Train against the revealed label after scoring both decision rules.
        double weight = Math.min(3, Math.sqrt((double) (counts[majority] + 1) / (counts[truth] + 1)));
        for (int c = 0; c < coefficients.length; c++) {
            double update = LEARNING_RATE * weight * ((truth == c ? 1 : 0) - probabilities[c]);
            for (int j = 0; j < x.length; j++) {
                coefficients[c][j] = 0.999 * coefficients[c][j] + update * x[j];
            }
        }
    }

    private static double[] inputs(double[] scores) {
        double[] x = new double[scores.length + 1];
        for (int c = 0; c < scores.length; c++) {
            x[c] = Math.log(Math.max(1e-4, scores[c])) / 3;
        }
        x[scores.length] = 1;
        return x;
    }

    private double[] posterior(double[] x) {
        double[] p = new double[coefficients.length];
        for (int c = 0; c < p.length; c++) {
            p[c] = 3 * x[c];
            for (int j = 0; j < x.length; j++) {
                p[c] += coefficients[c][j] * x[j];
            }
        }
        double max = p[winner(p)];
        double sum = 0;
        for (int c = 0; c < p.length; c++) {
            p[c] = Math.exp(p[c] - max);
            sum += p[c];
        }
        for (int c = 0; c < p.length; c++) {
            p[c] /= sum;
        }
        return p;
    }

    private static double[] blend(double[] scores, double[] probabilities) {
        double[] blended = new double[scores.length];
        for (int c = 0; c < scores.length; c++) {
            blended[c] = (1 - CORRECTION_SHARE) * scores[c] + CORRECTION_SHARE * probabilities[c];
        }
        return blended;
    }

    private boolean acceptable(int start, int end, int majority) {
        Metric baseline = score(start, end, majority, false);
        Metric alternative = score(start, end, majority, true);
        return alternative.changed() >= 3 && alternative.minoritySupport() >= 10
                && alternative.minority() > baseline.minority()
                && alternative.macro() >= baseline.macro() - MAX_MACRO_F1_LOSS;
    }

    private Metric score(int start, int end, int majority, boolean alternative) {
        int[] actual = new int[coefficients.length];
        int[] predicted = new int[coefficients.length];
        int[] hits = new int[coefficients.length];
        int changed = 0;
        for (int i = start; i < end; i++) {
            Row row = evidence.get(i);
            int prediction = alternative ? row.alternative() : row.base();
            actual[row.truth()]++;
            predicted[prediction]++;
            hits[row.truth()] += row.truth() == prediction ? 1 : 0;
            changed += row.base() != prediction ? 1 : 0;
        }
        int scored = 0;
        int minorities = 0;
        double sum = 0;
        double minoritySum = 0;
        for (int c = 0; c < actual.length; c++) {
            int denominator = actual[c] + predicted[c];
            if (denominator > 0) {
                double f1 = 2.0 * hits[c] / denominator;
                sum += f1;
                scored++;
                if (c != majority) {
                    minoritySum += f1;
                    minorities++;
                }
            }
        }
        return new Metric(scored == 0 ? 0 : sum / scored,
                minorities == 0 ? 0 : minoritySum / minorities, changed, end - start - actual[majority]);
    }

    private static int winner(double[] scores) {
        int best = 0;
        for (int c = 1; c < scores.length; c++) {
            if (scores[c] > scores[best]) {
                best = c;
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
