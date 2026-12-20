package org.caps.moa;

import java.io.Serializable;
import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.InstancesHeader;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import moa.classifiers.meta.StreamingGradientBoostedTrees;
import weka.classifiers.meta.LogitBoost;
import weka.classifiers.trees.REPTree;
import weka.core.Attribute;
import weka.core.DenseInstance;
import weka.core.Instances;
import weka.core.Utils;

/** Two time horizons for supervised, bounded batch boosting within the stream. */
final class GradientBoostBranch implements Serializable {
    private static final long serialVersionUID = 1L;
    static final int CAPACITY = 2;
    private static final int[] HORIZONS = {2000, 6000};
    private static final int PER_CLASS_CAPACITY = 768;
    private static final int[] TEMPORAL_HORIZONS = {800, 3200};
    private static final int EVALUATION_ROWS = 1200;
    private static final int REASSESS_ROWS = 2000;
    private static final int LOCAL_DRIFT_WINDOW = 250;
    private static final int LOCAL_DRIFT_QUORUM = 3;
    private static final double LOG_TWO = Math.log(2);

    enum TrainingMode {
        ORIGINAL(false, false), PREVALENCE_WEIGHTS(false, true),
        TEMPORAL(true, false), TEMPORAL_PREVALENCE(true, true),
        POST_DRIFT_BUFFER(true, false), SGBT_CHALLENGER(true, false);

        final boolean temporal;
        final boolean prevalenceWeights;

        TrainingMode(boolean temporal, boolean prevalenceWeights) {
            this.temporal = temporal;
            this.prevalenceWeights = prevalenceWeights;
        }

        int horizon(int slot) {
            return temporal ? TEMPORAL_HORIZONS[slot] : HORIZONS[slot];
        }
    }
    private static final int MIN_CLASS_SUPPORT = 20;
    private static final double FAST_SHARE = 0.5;

    private record Row(double[] features, int truth, int stablePrediction, double weight, long step)
            implements Serializable {}
    record Prediction(double[] activeScores, double[] referenceScores, int candidatePrediction,
            int[] withoutSlot, int sgbtPrediction) implements Serializable {
        Prediction(double[] scores, int candidatePrediction, int[] withoutSlot) {
            this(scores, scores, candidatePrediction, withoutSlot, -1);
        }
    }
    private record Trial(LogitBoost model, int slot, PairedF1Evidence evidence) implements Serializable {}

    private final Ring<Row>[] examples;
    private final Instances header;
    private final LogitBoost[] active = new LogitBoost[CAPACITY];
    private final int seed;
    private final TrainingMode mode;
    private final Ring<Integer>[] priorWindows;
    private final int[][] priorCounts;
    private final PairedF1Evidence[] activeEvidence;
    private final HashMap<Long, Long> localDriftTimes;
    private long postDriftStart = -EVALUATION_ROWS;
    private long postDriftEvents;
    private long postDriftFits;
    private StreamingGradientBoostedTrees sgbt;
    private PairedF1Evidence sgbtEvidence;
    private boolean sgbtSelected;
    private long sgbtUpdates;
    private long sgbtSelections;
    private long sgbtVotingRows;
    private long retired;
    private Trial trial;
    private int nextSlot;
    private long nextFit;
    private long fitted;
    private long promoted;
    private long changes;
    private int maxActive;

    GradientBoostBranch(int inputs, int classes, int seed) {
        this(inputs, classes, seed, TrainingMode.ORIGINAL);
    }

    @SuppressWarnings("unchecked")
    GradientBoostBranch(int inputs, int classes, int seed, TrainingMode mode) {
        this.seed = seed;
        this.mode = mode;
        localDriftTimes = mode == TrainingMode.POST_DRIFT_BUFFER ? new HashMap<>() : null;
        activeEvidence = mode.temporal ? new PairedF1Evidence[CAPACITY] : null;
        if (mode.prevalenceWeights) {
            priorWindows = (Ring<Integer>[]) new Ring<?>[CAPACITY];
            priorCounts = new int[CAPACITY][classes];
            for (int slot = 0; slot < CAPACITY; slot++) {
                priorWindows[slot] = new Ring<>(mode.horizon(slot));
            }
        } else {
            priorWindows = null;
            priorCounts = null;
        }
        int capacity = mode.temporal ? TEMPORAL_HORIZONS[1] : PER_CLASS_CAPACITY;
        examples = (Ring<Row>[]) new Ring<?>[classes];
        var attributes = new ArrayList<Attribute>(inputs + 1);
        for (int j = 0; j < inputs; j++) {
            attributes.add(new Attribute("x" + j));
        }
        List<String> labels = new ArrayList<>(classes);
        for (int c = 0; c < classes; c++) {
            labels.add(Integer.toString(c));
            examples[c] = new Ring<>(capacity);
        }
        attributes.add(new Attribute("class", labels));
        header = new Instances("caps_boost", attributes, 0);
        header.setClassIndex(inputs);
    }

    void initializeSgbt(InstancesHeader context) {
        if (mode != TrainingMode.SGBT_CHALLENGER) {
            return;
        }
        sgbt = Boolean.getBoolean("caps.packedFimtdd")
                ? new PackedFimtddSgbt() : new StreamingGradientBoostedTrees();
        sgbt.numberOfboostingIterations.setValue(16);
        sgbt.learningRateOption.setValue(0.1);
        sgbt.disableOneHotEncoding.set();
        sgbt.setRandomSeed(seed);
        sgbt.setModelContext(context);
        sgbt.prepareForUse();
        sgbtEvidence = new PairedF1Evidence(examples.length);
    }

    Prediction predict(double[] x, double[] stableScores) {
        return predict(x, stableScores, null);
    }

    Prediction predict(double[] x, double[] stableScores, Instance original) {
        if (trial == null && activeCount() == 0) {
            return new Prediction(stableScores, -1, null);
        }
        var instance = row(x, Utils.missingValue(), 1);
        double[][] predictions = new double[CAPACITY][];
        for (int i = 0; i < CAPACITY; i++) {
            if (active[i] != null) {
                predictions[i] = distribution(active[i], instance);
            }
        }
        double[] scores = mix(stableScores, predictions);
        int[] withoutSlot = activeEvidence == null ? null : new int[CAPACITY];
        if (withoutSlot != null) {
            for (int i = 0; i < CAPACITY; i++) {
                if (predictions[i] != null) {
                    double[] current = predictions[i];
                    predictions[i] = null;
                    withoutSlot[i] = Utils.maxIndex(mix(stableScores, predictions));
                    predictions[i] = current;
                }
            }
        }
        int sgbtPrediction = -1;
        double[] emitted = scores;
        if (sgbt != null && original != null && active[0] != null && sgbtUpdates > 0) {
            Instance unlabeled = original.copy();
            unlabeled.setClassValue(Double.NaN);
            double[] challenger = sgbt.getVotesForInstance(unlabeled);
            double sum = Utils.sum(challenger);
            if (challenger.length == examples.length && Double.isFinite(sum) && sum > 0) {
                for (int c = 0; c < challenger.length; c++) {
                    challenger[c] /= sum;
                }
                double[] shortBatch = predictions[0];
                predictions[0] = challenger;
                double[] alternative = mix(stableScores, predictions);
                predictions[0] = shortBatch;
                sgbtPrediction = Utils.maxIndex(alternative);
                if (sgbtSelected) {
                    emitted = alternative;
                }
            }
        }
        int candidatePrediction = -1;
        if (trial != null) {
            predictions[trial.slot()] = distribution(trial.model(), instance);
            candidatePrediction = Utils.maxIndex(mix(stableScores, predictions));
        }
        return new Prediction(emitted, scores, candidatePrediction, withoutSlot, sgbtPrediction);
    }

    void observe(double[] x, int truth, double weight, int stablePrediction, Prediction votes,
            int majority, long step, boolean scoring) {
        examples[truth].add(new Row(x, truth, stablePrediction, weight, step));
        if (priorWindows != null) {
            for (int slot = 0; slot < CAPACITY; slot++) {
                Integer evicted = priorWindows[slot].add(truth);
                priorCounts[slot][truth]++;
                if (evicted != null) {
                    priorCounts[slot][evicted]--;
                }
            }
        }
        if (!scoring) {
            return;
        }
        int incumbent = Utils.maxIndex(votes.referenceScores());
        int actual = Utils.maxIndex(votes.activeScores());
        changes += stablePrediction == actual ? 0 : 1;
        if (sgbtEvidence != null && votes.sgbtPrediction() >= 0) {
            sgbtVotingRows += sgbtSelected ? 1 : 0;
            sgbtEvidence.observe(truth, incumbent, votes.sgbtPrediction());
            if (sgbtEvidence.rows() >= EVALUATION_ROWS) {
                boolean select = accepts(sgbtEvidence, majority);
                sgbtSelections += select && !sgbtSelected ? 1 : 0;
                sgbtSelected = select;
                sgbtEvidence = new PairedF1Evidence(examples.length);
            }
        }
        if (activeEvidence != null && votes.withoutSlot() != null) {
            boolean compositionChanged = false;
            for (int slot = 0; slot < CAPACITY; slot++) {
                PairedF1Evidence evidence = activeEvidence[slot];
                if (evidence == null) {
                    continue;
                }
                evidence.observe(truth, votes.withoutSlot()[slot], incumbent);
                if (evidence.rows() >= REASSESS_ROWS) {
                    if (accepts(evidence, majority)) {
                        activeEvidence[slot] = new PairedF1Evidence(examples.length);
                    } else {
                        active[slot] = null;
                        activeEvidence[slot] = null;
                        if (slot == 0 && sgbt != null) {
                            sgbtSelected = false;
                            sgbtEvidence = new PairedF1Evidence(examples.length);
                        }
                        retired++;
                        compositionChanged = true;
                    }
                }
            }
            if (compositionChanged && trial != null) {
                trial = new Trial(trial.model(), trial.slot(), new PairedF1Evidence(examples.length));
            }
            if (compositionChanged) {
                // This sample's candidate was scored before the change of active pool.
                votes = new Prediction(votes.referenceScores(), -1, votes.withoutSlot());
            }
        }
        if (trial != null && votes.candidatePrediction() >= 0) {
            trial.evidence().observe(truth, incumbent, votes.candidatePrediction());
            if (trial.evidence().rows() >= EVALUATION_ROWS) {
                if (accepts(trial.evidence(), majority)) {
                    active[trial.slot()] = trial.model();
                    if (activeEvidence != null) {
                        activeEvidence[trial.slot()] = new PairedF1Evidence(examples.length);
                    }
                    promoted++;
                    maxActive = Math.max(maxActive, activeCount());
                }
                trial = null;
            }
        }
        if (trial == null && step >= nextFit) {
            LogitBoost learner = fit(step, nextSlot, majority);
            if (learner != null) {
                trial = new Trial(learner, nextSlot, new PairedF1Evidence(examples.length));
                nextSlot = (nextSlot + 1) % CAPACITY;
                fitted++;
            }
            nextFit = step + (learner == null ? 250 : EVALUATION_ROWS);
        }
    }

    void trainSgbt(Instance sample) {
        if (sgbt != null && sample.weight() > 0) {
            sgbt.trainOnInstance(sample);
            sgbtUpdates++;
        }
    }

    void observeTreeDrift(long expert, long step) {
        if (localDriftTimes == null) {
            return;
        }
        localDriftTimes.values().removeIf(previous -> step - previous >= LOCAL_DRIFT_WINDOW);
        localDriftTimes.put(expert, step);
        if (localDriftTimes.size() >= LOCAL_DRIFT_QUORUM) {
            observeDrift(step);
        }
    }

    void observeDrift(long step) {
        if (localDriftTimes == null || step - postDriftStart < EVALUATION_ROWS) {
            return;
        }
        postDriftStart = step;
        postDriftEvents++;
        localDriftTimes.clear();
        if (trial != null && trial.slot() == 0) {
            trial = null;
        }
        nextSlot = 0;
        nextFit = step + 249;
    }

    private boolean accepts(PairedF1Evidence evidence, int majority) {
        if (mode.temporal && evidence.nearBalancedBinary()) {
            return evidence.improvesBalancedBinary();
        }
        return evidence.improves(majority, MIN_CLASS_SUPPORT, true);
    }

    private LogitBoost fit(long step, int slot, int majority) {
        int horizon = mode.horizon(slot);
        boolean postDrift = mode == TrainingMode.POST_DRIFT_BUFFER && slot == 0 && postDriftStart >= 0;
        long cutoff = step - horizon + 1;
        if (postDrift) {
            cutoff = Math.max(cutoff, postDriftStart);
        }
        var data = new Instances(header, 0);
        int[] sizes = new int[examples.length];
        int total = 0;
        int represented = 0;
        for (int c = 0; c < examples.length; c++) {
            Ring<Row> recent = examples[c];
            for (int i = recent.size() - 1; i >= 0 && recent.get(i).step() >= cutoff; i--) {
                sizes[c]++;
            }
            total += sizes[c];
            represented += sizes[c] >= MIN_CLASS_SUPPORT ? 1 : 0;
        }
        if (total < 250 || represented < (postDrift ? examples.length : 2)) {
            return null;
        }
        int largest = 0;
        for (int size : sizes) {
            largest = Math.max(largest, size);
        }
        boolean balanced = mode.temporal && sizes.length == 2
                && Math.abs(sizes[0] - sizes[1]) <= 0.1 * total;
        if (mode.prevalenceWeights) {
            addPrevalenceWeightedRows(data, sizes, largest, slot, majority, balanced, step, horizon);
        } else if (postDrift) {
            addPostDriftRows(data, sizes, largest, majority, balanced, step, horizon);
        } else {
            for (int c = 0; c < sizes.length; c++) {
                Ring<Row> recent = examples[c];
                double classWeight = balanced ? 1 : Math.min(3, Math.sqrt((largest + 1.0) / (sizes[c] + 1)));
                for (int i = recent.size() - sizes[c]; i < recent.size(); i++) {
                    Row sample = recent.get(i);
                    double weight = sample.weight() * classWeight * referenceErrorWeight(sample, majority, balanced);
                    if (mode.temporal) {
                        weight *= Math.exp(-2 * LOG_TWO * (step - sample.step()) / horizon);
                    }
                    data.add(row(sample.features(), sample.truth(), weight));
                }
            }
        }
        var tree = new REPTree();
        tree.setNoPruning(true);
        tree.setMaxDepth(4);
        tree.setMinNum(8);
        var learner = new LogitBoost();
        learner.setClassifier(tree);
        learner.setNumIterations(16);
        learner.setShrinkage(0.25);
        learner.setSeed(seed + slot);
        try {
            learner.buildClassifier(data);
            postDriftFits += postDrift ? 1 : 0;
            return learner;
        } catch (Exception e) {
            throw new IllegalStateException("Could not train the CAPS boosting candidate.", e);
        }
    }

    private void addPostDriftRows(Instances data, int[] sizes, int largest,
            int majority, boolean balanced, long step, int horizon) {
        for (int c = 0; c < sizes.length; c++) {
            Ring<Row> recent = examples[c];
            int start = recent.size() - sizes[c];
            double referenceWeight = balanced ? 1 : Math.min(3, Math.sqrt((largest + 1.0) / (sizes[c] + 1)));
            double[] weighted = new double[sizes[c]];
            double originalTotal = 0;
            double hardTotal = 0;
            for (int i = start; i < recent.size(); i++) {
                Row sample = recent.get(i);
                double baseline = sample.weight() * referenceWeight * referenceErrorWeight(sample, majority, balanced)
                        * Math.exp(-2 * LOG_TWO * (step - sample.step()) / horizon);
                boolean falseMinority = sample.stablePrediction() != c && sample.stablePrediction() != majority;
                double weight = falseMinority && !balanced ? 2 * baseline : baseline;
                weighted[i - start] = weight;
                originalTotal += baseline;
                hardTotal += weight;
            }
            if (hardTotal > 0) {
                for (int i = start; i < recent.size(); i++) {
                    Row sample = recent.get(i);
                    data.add(row(sample.features(), sample.truth(), weighted[i - start] * originalTotal / hardTotal));
                }
            }
        }
    }

    private void addPrevalenceWeightedRows(Instances data, int[] sizes, int largest,
            int slot, int majority, boolean balanced, long step, int horizon) {
        double[][] withinClass = new double[sizes.length][];
        double[] actualWeight = new double[sizes.length];
        double[] targetShare = new double[sizes.length];
        double referenceTotal = 0;
        double targetTotal = 0;
        for (int c = 0; c < sizes.length; c++) {
            Ring<Row> recent = examples[c];
            int start = recent.size() - sizes[c];
            int[] confusions = new int[sizes.length];
            int falseAlarms = 0;
            for (int i = start; i < recent.size(); i++) {
                Row sample = recent.get(i);
                int prediction = sample.stablePrediction();
                if (prediction != c && prediction != majority) {
                    confusions[prediction]++;
                    falseAlarms++;
                }
            }
            withinClass[c] = new double[sizes[c]];
            double referenceWeight = balanced ? 1 : Math.min(3, Math.sqrt((largest + 1.0) / (sizes[c] + 1)));
            for (int i = start; i < recent.size(); i++) {
                Row sample = recent.get(i);
                int prediction = sample.stablePrediction();
                double hardness = 1;
                if (balanced) {
                    hardness = referenceErrorWeight(sample, majority, true);
                } else if (prediction != c) {
                    if (prediction != majority) {
                        hardness = 3 * Math.min(2, Math.sqrt((double) falseAlarms / confusions[prediction]));
                    } else if (c != majority) {
                        hardness = 2;
                    }
                }
                double exposure = sample.weight();
                if (mode.temporal) {
                    exposure *= Math.exp(-2 * LOG_TWO * (step - sample.step()) / horizon);
                }
                double weight = exposure * hardness;
                withinClass[c][i - start] = weight;
                actualWeight[c] += weight;
                referenceTotal += exposure * referenceWeight * referenceErrorWeight(sample, majority, balanced);
            }
            if (actualWeight[c] > 0) {
                targetShare[c] = Math.pow(priorCounts[slot][c], 0.75);
                targetTotal += targetShare[c];
            }
        }
        if (targetTotal <= 0) {
            return;
        }
        // Preserve the reference policy's total training weight while assigning fixed class budgets.
        for (int c = 0; c < sizes.length; c++) {
            if (actualWeight[c] == 0) {
                continue;
            }
            Ring<Row> recent = examples[c];
            int start = recent.size() - sizes[c];
            double scale = (targetShare[c] / targetTotal) * referenceTotal / actualWeight[c];
            for (int i = start; i < recent.size(); i++) {
                Row sample = recent.get(i);
                data.add(row(sample.features(), sample.truth(), withinClass[c][i - start] * scale));
            }
        }
    }

    private static double referenceErrorWeight(Row sample, int majority, boolean balanced) {
        boolean wrong = sample.stablePrediction() != sample.truth();
        return wrong && (balanced || sample.truth() != majority || sample.stablePrediction() != majority) ? 2 : 1;
    }

    private DenseInstance row(double[] features, double label, double weight) {
        double[] values = new double[features.length + 1];
        System.arraycopy(features, 0, values, 0, features.length);
        values[features.length] = label;
        var instance = new DenseInstance(weight, values);
        instance.setDataset(header);
        return instance;
    }

    private static double[] distribution(LogitBoost learner, DenseInstance instance) {
        try {
            return learner.distributionForInstance(instance);
        } catch (Exception e) {
            throw new IllegalStateException("Could not score the CAPS boosting candidate.", e);
        }
    }

    private static double[] mix(double[] stable, double[][] fast) {
        int members = 0;
        for (double[] votes : fast) {
            members += votes == null ? 0 : 1;
        }
        if (members == 0) {
            return stable;
        }
        double[] scores = new double[stable.length];
        for (int c = 0; c < scores.length; c++) {
            scores[c] = (1 - FAST_SHARE) * stable[c];
            for (double[] votes : fast) {
                if (votes != null) {
                    scores[c] += FAST_SHARE * votes[c] / members;
                }
            }
        }
        return scores;
    }

    int activeCount() {
        int count = 0;
        for (LogitBoost learner : active) {
            count += learner == null ? 0 : 1;
        }
        return count;
    }

    int maxActive() { return maxActive; }
    long fitted() { return fitted; }
    long promoted() { return promoted; }
    long changes() { return changes; }
    long retired() { return retired; }
    long postDriftEvents() { return postDriftEvents; }
    long postDriftFits() { return postDriftFits; }
    long sgbtUpdates() { return sgbtUpdates; }
    long sgbtSelections() { return sgbtSelections; }
    long sgbtVotingRows() { return sgbtVotingRows; }
    TrainingMode mode() { return mode; }
}
