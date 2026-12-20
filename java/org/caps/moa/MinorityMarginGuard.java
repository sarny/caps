package org.caps.moa;

import java.io.Serializable;
import java.util.Arrays;

/** Reassess minority promotion thresholds using previously labelled prequential scores. */
final class MinorityMarginGuard implements Serializable {
    private static final long serialVersionUID = 1L;
    private static final int WINDOW = 2000;
    private static final int REFRESH = 250;
    private static final int FIRST_REFRESH = 1000;
    private static final int MIN_CLASS_SUPPORT = 20;
    private static final int MIN_SWITCHES = 6;
    private static final int MIN_CONFIRM_SUPPORT = 10;
    private static final int MIN_CONFIRM_SWITCHES = 3;
    private static final double[] GRID = {0.005, 0.01, 0.02, 0.04, 0.08};
    private static final double EPSILON = 1e-12;

    private record Row(int truth, int winner, int runnerUp, double margin) implements Serializable {}
    private record Score(double macroF1, double recentF1, double precision, double recentPrecision,
            int gained, int switches, int recentGained) {}

    private Ring<Row> history = new Ring<>(WINDOW);
    private final double[] thresholds;
    private final boolean holdPrecision;
    private final boolean confirmOnLaterBlock;
    private final boolean postDriftOnly;
    private boolean driftObserved;
    private int sinceRefresh;
    private long overrides;
    private long nonzeroRefreshes;

    MinorityMarginGuard(int classes) {
        this(classes, false);
    }

    MinorityMarginGuard(int classes, boolean holdPrecision) {
        this(classes, holdPrecision, false);
    }

    MinorityMarginGuard(int classes, boolean holdPrecision, boolean confirmOnLaterBlock) {
        this(classes, holdPrecision, confirmOnLaterBlock, false);
    }

    MinorityMarginGuard(int classes, boolean holdPrecision, boolean confirmOnLaterBlock,
            boolean postDriftOnly) {
        thresholds = new double[classes];
        this.holdPrecision = holdPrecision;
        this.confirmOnLaterBlock = confirmOnLaterBlock;
        this.postDriftOnly = postDriftOnly;
        Arrays.fill(thresholds, -1.0);
    }

    int proposedClass(double[] scores, int winner, int majority) {
        if (winner != majority) {
            return -1;
        }
        int runner = runnerUp(scores, winner);
        return scores[winner] - scores[runner] <= thresholds[runner] ? runner : -1;
    }

    void observe(double[] scores, int winner, int majority, int truth, boolean drifted) {
        if (proposedClass(scores, winner, majority) >= 0) {
            overrides++;
        }
        if (drifted) {
            driftObserved = true;
            history = new Ring<>(WINDOW);
            sinceRefresh = 0;
            Arrays.fill(thresholds, -1.0);
            return;
        }
        if (postDriftOnly && !driftObserved) {
            return;
        }
        int runner = winner == majority ? runnerUp(scores, winner) : -1;
        history.add(new Row(truth, winner, runner, runner < 0 ? 1 : scores[winner] - scores[runner]));
        sinceRefresh++;
        if (history.size() >= FIRST_REFRESH && sinceRefresh >= REFRESH) {
            if (confirmOnLaterBlock) {
                refreshOnSeparateBlocks();
            } else {
                refresh();
            }
            sinceRefresh = 0;
        }
    }

    private void refreshOnSeparateBlocks() {
        Arrays.fill(thresholds, -1.0);
        int end = history.size();
        int split = end * 2 / 3;
        int[] tuningSupport = new int[thresholds.length];
        int[] confirmationSupport = new int[thresholds.length];
        for (int i = 0; i < end; i++) {
            int[] support = i < split ? tuningSupport : confirmationSupport;
            support[history.get(i).truth()]++;
        }
        double tuningF1 = evaluate(-1, 0, split).macroF1();
        double confirmationF1 = evaluate(-1, split, end).macroF1();
        boolean enabled = false;
        for (int c = 0; c < thresholds.length; c++) {
            if (tuningSupport[c] < MIN_CLASS_SUPPORT || confirmationSupport[c] < MIN_CONFIRM_SUPPORT) {
                continue;
            }
            double chosen = -1;
            int bestGain = 0;
            double chosenTuningF1 = tuningF1;
            double tuningPrecision = holdPrecision ? evaluate(c, 0, split).precision() : 0;
            double confirmationPrecision = holdPrecision ? evaluate(c, split, end).precision() : 0;
            for (double threshold : GRID) {
                thresholds[c] = threshold;
                Score attempt = evaluate(c, 0, split);
                if (attempt.switches() >= MIN_SWITCHES && attempt.gained() > bestGain
                        && attempt.macroF1() >= tuningF1 - EPSILON
                        && (!holdPrecision || attempt.precision() >= tuningPrecision - EPSILON)) {
                    chosen = threshold;
                    bestGain = attempt.gained();
                    chosenTuningF1 = attempt.macroF1();
                }
            }
            thresholds[c] = chosen;
            if (chosen < 0) {
                continue;
            }
            // Confirm only the threshold selected by the older block.
            Score confirm = evaluate(c, split, end);
            if (confirm.switches() < MIN_CONFIRM_SWITCHES || confirm.gained() == 0
                    || confirm.macroF1() < confirmationF1 - EPSILON
                    || (holdPrecision && confirm.precision() < confirmationPrecision - EPSILON)) {
                thresholds[c] = -1;
                continue;
            }
            enabled = true;
            tuningF1 = chosenTuningF1;
            confirmationF1 = confirm.macroF1();
        }
        if (enabled) {
            nonzeroRefreshes++;
        }
    }

    private void refresh() {
        Arrays.fill(thresholds, -1.0);
        int[] support = new int[thresholds.length];
        for (int i = 0; i < history.size(); i++) {
            support[history.get(i).truth()]++;
        }
        Score accepted = evaluate(-1);
        boolean enabled = false;
        for (int c = 0; c < thresholds.length; c++) {
            if (support[c] < MIN_CLASS_SUPPORT) {
                continue;
            }
            double best = -1;
            Score bestScore = accepted;
            Score classBaseline = holdPrecision ? evaluate(c) : null;
            int bestGain = 0;
            for (double threshold : GRID) {
                thresholds[c] = threshold;
                Score attempt = evaluate(c);
                if (attempt.switches() < MIN_SWITCHES || attempt.recentGained() == 0
                        || attempt.gained() <= bestGain
                        || attempt.macroF1() < accepted.macroF1() - EPSILON
                        || attempt.recentF1() < accepted.recentF1() - EPSILON
                        || (classBaseline != null
                            && (attempt.precision() < classBaseline.precision() - EPSILON
                                || attempt.recentPrecision() < classBaseline.recentPrecision() - EPSILON))) {
                    continue;
                }
                best = threshold;
                bestScore = attempt;
                bestGain = attempt.gained();
            }
            thresholds[c] = best;
            if (best >= 0) {
                enabled = true;
                accepted = bestScore;
            }
        }
        if (enabled) {
            nonzeroRefreshes++;
        }
    }

    private Score evaluate(int target) {
        return evaluate(target, 0, history.size());
    }

    private Score evaluate(int target, int start, int end) {
        Confusion all = new Confusion(thresholds.length);
        Confusion recent = new Confusion(thresholds.length);
        int midpoint = start + (end - start) / 2;
        int gained = 0, recentGained = 0, switches = 0;
        for (int i = start; i < end; i++) {
            Row row = history.get(i);
            int prediction = row.winner();
            if (row.runnerUp() >= 0 && row.margin() <= thresholds[row.runnerUp()]) {
                prediction = row.runnerUp();
                if (prediction == target) {
                    switches++;
                    if (target == row.truth()) {
                        gained++;
                        if (i >= midpoint) {
                            recentGained++;
                        }
                    }
                }
            }
            all.add(row.truth(), prediction);
            if (i >= midpoint) {
                recent.add(row.truth(), prediction);
            }
        }
        return new Score(all.macroF1(), recent.macroF1(), all.precision(target),
                recent.precision(target), gained, switches, recentGained);
    }

    private static int runnerUp(double[] scores, int winner) {
        int runner = winner == 0 ? 1 : 0;
        for (int i = 0; i < scores.length; i++) {
            if (i != winner && scores[i] > scores[runner]) {
                runner = i;
            }
        }
        return runner;
    }

    long overrides() {
        return overrides;
    }

    long nonzeroRefreshes() {
        return nonzeroRefreshes;
    }

    private static final class Confusion {
        private final int[] truth;
        private final int[] predicted;
        private final int[] correct;

        Confusion(int classes) {
            truth = new int[classes];
            predicted = new int[classes];
            correct = new int[classes];
        }

        void add(int label, int prediction) {
            truth[label]++;
            predicted[prediction]++;
            if (label == prediction) {
                correct[label]++;
            }
        }

        double macroF1() {
            double sum = 0;
            int support = 0;
            for (int c = 0; c < truth.length; c++) {
                int denominator = truth[c] + predicted[c];
                if (denominator > 0) {
                    sum += 2.0 * correct[c] / denominator;
                    support++;
                }
            }
            return support > 0 ? sum / support : 0;
        }

        double precision(int label) {
            return label < 0 || predicted[label] == 0 ? 0 : (double) correct[label] / predicted[label];
        }
    }
}
