package org.caps.moa;

import com.yahoo.labs.samoa.instances.Attribute;
import com.yahoo.labs.samoa.instances.InstancesHeader;
import java.io.Serializable;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

/** Bounded binary HATs trained on the stream's observed class confusions. */
final class PairwiseSpecialists implements Serializable {
    private static final long serialVersionUID = 1L;
    static final int CAPACITY = 4;
    private static final int MIN_SUPPORT = 20;
    private static final int MIN_CONFUSIONS = 12;
    private static final int WINDOW = 1200;

    record Pair(int first, int second) implements Serializable {}
    private record Error(int truth, int prediction) implements Serializable {}
    record Prediction(int forestWinner, double[] forestScores, double[] pairScores) implements Serializable {}

    private final int[][] confusions;
    private final int[] support;
    private Ring<Error> errors = new Ring<>(WINDOW);
    private final ArrayList<Specialist> specialists = new ArrayList<>(CAPACITY);
    private final Random random;
    private long trainingUpdates;
    private long decisionsChanged;

    PairwiseSpecialists(int classes, int seed) {
        confusions = new int[classes][classes];
        support = new int[classes];
        random = new Random(seed ^ 0xD1B54A32D192ED03L);
    }

    int size() { return specialists.size(); }
    long trainingUpdates() { return trainingUpdates; }
    long decisionsChanged() { return decisionsChanged; }

    Prediction predict(double[] x, int forestWinner, double[] forestScores) {
        double[] scores = new double[size()];
        for (int i = 0; i < size(); i++) {
            scores[i] = specialists.get(i).score(x);
        }
        return new Prediction(forestWinner, forestScores.clone(), scores);
    }

    void adjust(double[] scores, Prediction prediction) {
        int winner = prediction.forestWinner();
        int contender = -1;
        double strength = 0.0;
        double vote = 0.0;
        for (int i = 0; i < size(); i++) {
            Specialist model = specialists.get(i);
            int other = model.other(winner);
            double gain = model.gain();
            if (other < 0 || !Double.isFinite(prediction.pairScores()[i]) || gain <= 0) {
                continue;
            }
            if (contender < 0 || scores[other] > scores[contender]) {
                contender = other;
                strength = vote = 0.0;
            }
            if (other == contender) {
                strength += gain;
                double first = prediction.pairScores()[i];
                vote += gain * (winner == model.pair.first() ? first : 1 - first);
            }
        }
        if (contender >= 0) {
            double blend = Math.min(0.35, 2 * strength);
            double mass = scores[winner] + scores[contender];
            scores[winner] = (1 - blend) * scores[winner] + blend * mass * vote / strength;
            scores[contender] = mass - scores[winner];
        }
    }

    void train(Prediction prediction, int actual, int finalPrediction, double[] x, double weight) {
        int base = prediction.forestWinner();
        decisionsChanged += finalPrediction == base ? 0 : 1;
        record(actual, base);
        for (int i = 0; i < size(); i++) {
            Specialist model = specialists.get(i);
            if (model.other(actual) < 0) {
                continue;
            }
            double pairScore = prediction.pairScores()[i];
            if (Double.isFinite(pairScore)) {
                model.observe(actual, prediction.forestScores(), pairScore);
            }
            model.train(x, actual, model.other(actual) == base ? 2 * weight : weight);
            trainingUpdates++;
        }
    }

    private void record(int actual, int predicted) {
        Error old = errors.add(new Error(actual, predicted));
        if (old != null) {
            support[old.truth()]--;
            confusions[old.truth()][old.prediction()]--;
        }
        support[actual]++;
        confusions[actual][predicted]++;
    }

    Pair propose() {
        Pair best = null;
        double priority = 0;
        for (int a = 0; a < support.length; a++) {
            for (int b = a + 1; b < support.length; b++) {
                int errorsForPair = confusions[a][b] + confusions[b][a];
                if (support[a] < MIN_SUPPORT || support[b] < MIN_SUPPORT || errorsForPair < MIN_CONFUSIONS) {
                    continue;
                }
                Pair pair = new Pair(a, b);
                long assigned = specialists.stream().filter(s -> s.pair.equals(pair)).count();
                double value = ((double) confusions[a][b] / support[a]
                        + (double) confusions[b][a] / support[b]) / (1 + assigned);
                if (value > priority) {
                    best = pair;
                    priority = value;
                }
            }
        }
        return best;
    }

    Specialist add(Pair pair, InstancesHeader header, int seed, long id) {
        var specialist = new Specialist(pair, header, random, seed, id);
        specialists.add(specialist);
        return specialist;
    }

    boolean resetAfterDrift() {
        errors = new Ring<>(WINDOW);
        Arrays.fill(support, 0);
        for (int[] row : confusions) {
            Arrays.fill(row, 0);
        }
        Specialist weakest = null;
        for (Specialist s : specialists) {
            if (weakest == null || s.gain() < weakest.gain()) {
                weakest = s;
            }
        }
        boolean retired = specialists.remove(weakest);
        for (Specialist s : specialists) {
            s.resetEvidence();
        }
        return retired;
    }

    static final class Specialist implements Serializable {
        private static final long serialVersionUID = 1L;
        private final Pair pair;
        private final CAPS.TreeSubspace subspace;
        private final CAPS.BudgetedHAT tree;
        private final int[] evidence = new int[2];
        private final double[] relativeRecall = new double[2];
        private final double[] logWeight = new double[2];

        Specialist(Pair pair, InstancesHeader header, Random random, int seed, long id) {
            this.pair = pair;
            var target = new Attribute("pair_target", List.of("first", "second"));
            subspace = new CAPS.TreeSubspace(header, random, target);
            tree = new CAPS.BudgetedHAT();
            tree.maxByteSizeOption.setValue(CAPS.HAT_BYTES);
            tree.memoryEstimatePeriodOption.setValue(CAPS.HAT_ESTIMATE_PERIOD);
            tree.gracePeriodOption.setValue(20 + random.nextInt(180));
            tree.setRandomSeed(seed + (int) id);
            tree.setModelContext(subspace.header());
            tree.prepareForUse();
        }

        int other(int label) {
            return label == pair.first() ? pair.second() : label == pair.second() ? pair.first() : -1;
        }

        double score(double[] x) {
            double[] votes = tree.getVotesForInstance(subspace.project(x, Double.NaN, 1));
            double first = (votes.length > 0 ? votes[0] : 0) * Math.exp(logWeight[0]);
            double second = (votes.length > 1 ? votes[1] : 0) * Math.exp(logWeight[1]);
            double sum = first + second;
            return sum > 0 && Double.isFinite(sum) ? first / sum : Double.NaN;
        }

        void observe(int actual, double[] forest, double first) {
            int label = actual == pair.first() ? 0 : 1;
            int base = forest[pair.first()] >= forest[pair.second()] ? 0 : 1;
            int prediction = first >= 0.5 ? 0 : 1;
            int gain = (prediction == label ? 1 : 0) - (base == label ? 1 : 0);
            relativeRecall[label] = evidence[label] == 0 ? gain : 0.99 * relativeRecall[label] + 0.01 * gain;
            evidence[label]++;
            logWeight[prediction] += prediction == label ? Math.log1p(0.15) : Math.log1p(-0.06);
            double max = Math.max(logWeight[0], logWeight[1]);
            logWeight[0] -= max;
            logWeight[1] -= max;
        }

        double gain() {
            return evidence[0] < MIN_SUPPORT || evidence[1] < MIN_SUPPORT ? 0
                    : Math.max(0, (relativeRecall[0] + relativeRecall[1]) / 2);
        }

        void train(double[] x, int actual, double weight) {
            if (other(actual) >= 0) {
                tree.trainOnInstance(subspace.project(x, actual == pair.first() ? 0 : 1, weight));
            }
        }

        void resetEvidence() {
            Arrays.fill(evidence, 0);
            Arrays.fill(relativeRecall, 0);
        }
    }
}
