package org.caps.moa;

import com.yahoo.labs.samoa.instances.Attribute;
import com.yahoo.labs.samoa.instances.DenseInstance;
import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.Instances;
import com.yahoo.labs.samoa.instances.InstancesHeader;
import com.github.javacliparser.FlagOption;
import com.github.javacliparser.IntOption;
import com.github.javacliparser.MultiChoiceOption;
import java.io.Serializable;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.Iterator;
import java.util.List;
import java.util.Random;
import java.util.function.Consumer;
import moa.classifiers.AbstractClassifier;
import moa.classifiers.MultiClassClassifier;
import moa.classifiers.bayes.NaiveBayes;
import moa.classifiers.core.driftdetection.ADWIN;
import moa.classifiers.functions.SGDMultiClass;
import moa.classifiers.lazy.kNN;
import moa.classifiers.trees.HoeffdingAdaptiveTree;
import moa.classifiers.trees.RandomSubspaceHT;
import moa.core.Measurement;
import moa.core.MiscUtils;
import moa.core.SizeOf;

/** Native MOA implementation of Candidate-Assessed Prequential Selection. */
public final class CAPS extends AbstractClassifier implements MultiClassClassifier {
    private static final long serialVersionUID = 1L;
    static final int MIN_EXPERTS = 6;
    static final int MAX_EXPERTS = 20;
    private static final int RANDOM_SUBSPACE_TREES = 10;
    private static final int MAX_TREE_CANDIDATES = 2;
    private static final int TREE_TRIAL_ROWS = 1200;
    private static final int TREE_WARNING_WARMUP = 400;
    private static final int TREE_RETRY_COOLDOWN = 600;
    private static final double VOTE_F1_DECAY = 0.995;
    private static final double VOTE_F1_PRIOR = 2.0;
    private static final int TREE_HEAVY_FLOOR = 7;
    static final int HAT_BYTES = 16 * 1024 * 1024;
    static final int HAT_ESTIMATE_PERIOD = 10_000;
    private static final int PERIOD = 600;
    private static final int GRACE = 1200;
    private static final int CLASS_COOLDOWN = 1200;
    private static final int POST_DRIFT_COOLDOWN = 300;
    private static final int MIN_REPLAY_SUPPORT = 10;
    private static final int WARM_START_PER_CLASS = 50;
    private static final int REPLAY_K = 5;
    private static final double BETA = 1.5;
    private static final double THETA = 0.02;
    private static final double POISSON_BASE_RATE = 6.0;
    private static final double POISSON_CLASS_DECAY = 0.99;
    private static final int TARGET_REPLAY_INTERVAL = 16;
    private static final int TARGET_RECALL_WINDOW = 20;
    private static final int TARGET_RECALL_DROP = 2;
    private static final int TARGET_REPLAY_HISTORY = 64;
    private static final int TARGET_REPLAY_RECIPIENTS = 2;

    public final FlagOption replayDoubleFaultOption = new FlagOption(
            "replayDoubleFault", 'f', "Prefer complementary replay recipients at similar recall.");
    public final FlagOption pruningDoubleFaultOption = new FlagOption(
            "pruningDoubleFault", 'q', "Prefer removing redundant experts at similar recall.");
    public final FlagOption ddcwDiversityOption = new FlagOption(
            "ddcwDiversity", 'd', "Adjust expert weights using the original DDCW windowed Q statistic.");
    public final FlagOption minorityMarginGuardOption = new FlagOption(
            "minorityMarginGuard", 'j', "Use a past-data Macro F1 guard for close minority predictions.");
    public final FlagOption minorityMarginPrecisionOption = new FlagOption(
            "minorityMarginPrecision", 'u', "Also require class precision to hold for margin promotions.");
    public final FlagOption minorityMarginValidationOption = new FlagOption(
            "minorityMarginValidation", 'v', "Confirm the margin threshold on a later historical block.");
    public final FlagOption minorityMarginPostDriftOption = new FlagOption(
            "minorityMarginPostDrift", 'z', "Collect margin evidence only after a drift alarm.");
    public final FlagOption pairedErrorReplayOption = new FlagOption(
            "pairedErrorReplay", 'b', "Replace two replay draws with opposite errors from one class pair.");
    public final FlagOption backgroundExpertOption = new FlagOption(
            "backgroundExpert", 'h', "Evaluate a shadow expert after a minority recall drop.");
    public final IntOption backgroundExpertCountOption = new IntOption(
            "backgroundExpertCount", 'k', "Maximum number of simultaneous background candidates.", 1, 1, 3);
    public final FlagOption backgroundTargetF1Option = new FlagOption(
            "backgroundTargetF1", 'i', "Require improved target-class F1 and unchanged or better recall and Macro F1.");
    public final FlagOption treeHeavySubspacesOption = new FlagOption(
            "treeHeavySubspaces", 'y', "Start with more HATs and use a fixed random feature subset per tree.");
    public final FlagOption maintainSevenTreesOption = new FlagOption(
            "maintainSevenTrees", 's', "Maintain at least seven HATs in the tree-heavy pool.");
    public final FlagOption alternativeExpertsOption = new FlagOption(
            "alternativeExperts", 'a', "Use logistic SGD, Gaussian Naive Bayes and bounded kNN with the seven-tree pool.");
    public final FlagOption nbKnnExpertsOption = new FlagOption(
            "nbKnnExperts", 'n', "Use LDA, Gaussian Naive Bayes and bounded kNN with the seven-tree pool.");
    public final FlagOption adaptivePoissonBaggingOption = new FlagOption(
            "adaptivePoissonBagging", 'o', "Use ROSE-style Poisson weights on arriving examples instead of replay.");
    public final FlagOption randomSubspacePoolOption = new FlagOption(
            "randomSubspacePool", 'g', "Keep ten ROSE RandomSubspaceHT trees and fill additional slots with Naive Bayes.");
    public final FlagOption minorityF1VotingOption = new FlagOption(
            "minorityF1Voting", 'w', "Weight each minority class vote by the expert's recent prequential F1.");
    public final FlagOption calibratedMinorityVotingOption = new FlagOption(
            "calibratedMinorityVoting", 'x', "Select a minority vote factor on past labelled predictions.");
    public final FlagOption minorityF1RecoveryOption = new FlagOption(
            "minorityF1Recovery", 'l', "Refresh a tree when the prequential F1 of a minority class drops.");
    public final FlagOption stackedMinorityVotingOption = new FlagOption(
            "stackedMinorityVoting", 'M', "Learn an online softmax correction of the ensemble vote.");
    public final FlagOption localTreeRenewalOption = new FlagOption(
            "localTreeRenewal", 'R', "Train and prospectively evaluate a replacement tree after local warnings.");
    public final FlagOption gradientBoostBranchOption = new FlagOption(
            "gradientBoostBranch", 'G', "Add a short-memory boosting branch with prequential promotion.");
    public final FlagOption weakTreePruningOption = new FlagOption(
            "weakTreePruning", 'P', "Allow ordinary weak-tree pruning alongside local shadow renewal.");
    public final FlagOption roseVotingOption = new FlagOption(
            "roseVoting", 'V', "Use ROSE Kappa times accuracy voting over the most recent 1000 outcomes.");
    public final FlagOption boostPrevalenceWeightsOption = new FlagOption(
            "boostPrevalenceWeights", 'W', "Allocate boosting training weight from uncapped stream prevalence.");
    public final FlagOption boostTemporalMemoryOption = new FlagOption(
            "boostTemporalMemory", 'T', "Use recency-weighted boosting horizons and periodically review active models.");
    public final FlagOption boostPostDriftBufferOption = new FlagOption(
            "boostPostDriftBuffer", 'B', "Restart the short booster using labelled examples from the detected concept.");
    public final FlagOption boostSgbtChallengerOption = new FlagOption(
            "boostSgbtChallenger", 'S', "Allow an online SGBT to replace the short LogitBoost vote after paired validation.");
    public final FlagOption nbOnlyCompanionsOption = new FlagOption(
            "nbOnlyCompanions", 'p', "Use Gaussian Naive Bayes for every non-tree slot.");
    public final FlagOption targetedPoissonReplayOption = new FlagOption(
            "targetedPoissonReplay", 't', "Add limited minority replay when recent class recall declines.");
    public final MultiChoiceOption forestModeOption = new MultiChoiceOption(
            "forestMode", 'e', "Use an all-tree CAPS pool with optional binary specialists.",
            new String[]{"off", "forest", "specialists"},
            new String[]{"Original pool", "Multiclass HAT only", "Multiclass and pairwise HAT"}, 0);
    public final MultiChoiceOption singleExpertReplacementOption = new MultiChoiceOption(
            "singleExpertReplacement", 'c', "Replace one companion in the seven-tree pool.",
            new String[]{"none", "logistic_sgd", "naive_bayes", "knn"},
            new String[]{"Original companions", "Logistic SGD for LDA", "Naive Bayes for one perceptron",
                    "Bounded kNN for one perceptron"}, 0);
    public final IntOption minimumExpertsOption = new IntOption(
            "minimumExperts", 'm', "Initial and minimum expert count.", MIN_EXPERTS, MIN_EXPERTS, MAX_EXPERTS);

    public CAPS() {
        minimumExpertsOption.setValue(10);
        randomSubspacePoolOption.set();
        ddcwDiversityOption.set();
        adaptivePoissonBaggingOption.set();
        localTreeRenewalOption.set();
        gradientBoostBranchOption.set();
        weakTreePruningOption.set();
        roseVotingOption.set();
        boostTemporalMemoryOption.set();
        boostSgbtChallengerOption.set();
    }

    private static AbstractClassifier newSubspaceTree(int inputs, int seed) {
        var tree = new RandomSubspaceHT();
        int half = inputs / 2;
        tree.subspaceSizeOption.setValue(half + 1 + new Random(seed).nextInt(inputs - half));
        tree.maxByteSizeOption.setValue(HAT_BYTES);
        tree.memoryEstimatePeriodOption.setValue(HAT_ESTIMATE_PERIOD);
        tree.setRandomSeed(seed);
        return tree;
    }

    private enum Kind {
        HAT, LDA, PERCEPTRON, LOGISTIC_SGD, NAIVE_BAYES, NEAREST_NEIGHBORS, RANDOM_SUBSPACE_HT;

        boolean isAnchor() {
            return this == LDA || this == LOGISTIC_SGD;
        }
    }
    private static final Kind[] INITIAL = {
        Kind.HAT, Kind.LDA, Kind.PERCEPTRON, Kind.HAT, Kind.PERCEPTRON, Kind.PERCEPTRON
    };
    private static final Kind[] TREE_HEAVY_INITIAL = {
        Kind.HAT, Kind.LDA, Kind.PERCEPTRON, Kind.HAT, Kind.HAT, Kind.PERCEPTRON
    };
    private static final Kind[] ALTERNATIVE_INITIAL = {
        Kind.HAT, Kind.LOGISTIC_SGD, Kind.NAIVE_BAYES, Kind.HAT, Kind.HAT, Kind.NEAREST_NEIGHBORS
    };

    private record Sample(double[] features, int label, double weight) implements Serializable {}
    private record RecentPrediction(Sample sample, int predicted) implements Serializable {}
    private record ReplayError(Sample sample, long step) implements Serializable {}
    private record ErrorPair(Sample missedMinority, Sample falseAlarm) {}
    private record Outcome(int label, boolean correct) implements Serializable {}
    private record Votes(double[] features, Expert[] experts, int[] predictions, double[] ensemble,
            PairwiseSpecialists.Prediction pairPrediction, List<TreeComparison> treeComparisons,
            GradientBoostBranch.Prediction boostPrediction)
            implements Serializable {}
    private record TreeTrial(Expert incumbent, Expert candidate, PairedF1Evidence evidence, Random draws)
            implements Serializable {}
    private record TreeComparison(TreeTrial trial, int alternative, int candidatePrediction)
            implements Serializable {}
    private ShadowVote shadowVote;
    private record ShadowVote(BackgroundTrial trial, int[] replacementPredictions, int[] expertPredictions)
            implements Serializable {}
    record ReplayDraw(int label, int index, boolean fallback, long[] recipients) {}
    transient Consumer<ReplayDraw> replayTrace;

    private ArrayList<Expert> experts;
    private long nextExpertId;
    private int classes;
    private int inputs;
    private long seen;
    private int postDrift;
    private Ring<Sample> history;
    private Ring<Sample>[] byClass;
    private ArrayList<Sample>[] fallback;
    private Ring<Integer> labelWindow;
    private int[] counts;
    private Ring<Outcome> recent;
    private int[] recentSupport;
    private int[] recentCorrect;
    private double[] recall;
    private double[] bestRecall;
    private long[] recallSupport;
    private long[] lastTrigger;
    private double[] mean;
    private double[] m2;
    private double[] std;
    private long stdStep;
    private AdaptiveReplay adaptive;
    private boolean adaptiveEnabled;
    private PageHinkley detector;
    private ArrayList<TreeTrial> treeTrials;
    private GradientBoostBranch boostBranch;
    private int stablePoolLimit;
    private int maximumActiveExperts;
    private long treeWarnings;
    private long treeDrifts;
    private long treeCandidates;
    private long treePromotions;
    private long weakTreesPruned;
    private MinorityVoteCalibration voteCalibration;
    private StackedMinorityVote stackedVote;
    private MinorityF1Drift minorityF1Drift;
    private Ring<RecentPrediction> recoveryBuffer;
    private long minorityF1Recoveries;
    private Random rng;
    private Votes pending;
    private long driftAlarms;
    private ArrayList<Long> driftPoints;
    private long addedExperts;
    private long removedExperts;
    private long replayDraws;
    private long fallbackDraws;
    private long replayUpdates;
    private long cacheHits;
    private long ldaUpdates;
    private long logisticUpdates;
    private int[] doubleFaultPosition;
    private long doubleFaultRankingChanges;
    private long doubleFaultRemovalChanges;
    private int minimumExperts;
    private int minimumObservedExperts;
    private int maximumObservedExperts;
    private int minimumObservedHats;
    private int minimumObservedSubspaceTrees;
    private int minimumHats;
    private Kind singleExpertReplacement;
    private double[] poissonClassFrequency;
    private Random poissonRandom;
    private long poissonDraws;
    private long poissonWeight;
    private Ring<Boolean>[] targetedRecall;
    private Random targetedReplayRandom;
    private boolean forestPool;
    private PairwiseSpecialists pairwise;
    private long pairwiseStarted;
    private long pairwiseRetired;
    private int qWindowPosition;
    private long qWindowUpdates;
    private MinorityMarginGuard minorityMarginGuard;
    private ReplayError[][] replayErrors;
    private int pairedReplayCadence;
    private long pairedReplayEvents;
    private BackgroundTrial background;
    private long backgroundStarted;
    private long backgroundPromoted;
    private long backgroundPromotionEvents;
    private long backgroundJointPromotions;

    @Override
    public boolean isRandomizable() {
        return true;
    }

    @Override
    public void resetLearningImpl() {
        experts = new ArrayList<>(MAX_EXPERTS + 1);
        classes = 0;
        nextExpertId = 0;
        seen = 0;
        postDrift = 0;
        driftAlarms = addedExperts = removedExperts = 0;
        driftPoints = new ArrayList<>();
        replayDraws = fallbackDraws = replayUpdates = cacheHits = ldaUpdates = logisticUpdates = 0;
        doubleFaultRankingChanges = 0;
        doubleFaultRemovalChanges = 0;
        minimumExperts = minimumExpertsOption.getValue();
        forestPool = !forestModeOption.getChosenLabel().equals("off");
        pairwise = null;
        pairwiseStarted = pairwiseRetired = 0;
        minimumHats = maintainSevenTreesOption.isSet() ? TREE_HEAVY_FLOOR : 0;
        if (minimumHats > 0 && (!treeHeavySubspacesOption.isSet() || minimumExperts < 10)) {
            throw new IllegalArgumentException("The seven-tree minimum requires treeHeavySubspaces and a pool of at least ten experts.");
        }
        if (alternativeExpertsOption.isSet() && minimumHats == 0) {
            throw new IllegalArgumentException("The alternative experts require the seven-tree minimum.");
        }
        if (nbKnnExpertsOption.isSet() && (minimumHats == 0 || alternativeExpertsOption.isSet())) {
            throw new IllegalArgumentException("NB and kNN with LDA require the original seven-tree configuration.");
        }
        singleExpertReplacement = switch (singleExpertReplacementOption.getChosenLabel()) {
            case "logistic_sgd" -> Kind.LOGISTIC_SGD;
            case "naive_bayes" -> Kind.NAIVE_BAYES;
            case "knn" -> Kind.NEAREST_NEIGHBORS;
            default -> null;
        };
        if (singleExpertReplacement != null
                && (minimumHats == 0 || alternativeExpertsOption.isSet() || nbKnnExpertsOption.isSet())) {
            throw new IllegalArgumentException("A single replacement requires the original seven-tree configuration.");
        }
        if (nbOnlyCompanionsOption.isSet() && (minimumHats == 0 || singleExpertReplacement != null
                || alternativeExpertsOption.isSet() || nbKnnExpertsOption.isSet())) {
            throw new IllegalArgumentException("The HAT and NB pool requires the seven-tree minimum and its own pool configuration.");
        }
        if (targetedPoissonReplayOption.isSet() && !adaptivePoissonBaggingOption.isSet()) {
            throw new IllegalArgumentException("Targeted Poisson replay requires adaptive Poisson bagging.");
        }
        if (forestPool && (!treeHeavySubspacesOption.isSet() || !adaptivePoissonBaggingOption.isSet()
                || minimumExperts < 12 || alternativeExpertsOption.isSet() || nbKnnExpertsOption.isSet()
                || nbOnlyCompanionsOption.isSet() || singleExpertReplacement != null
                || targetedPoissonReplayOption.isSet())) {
            throw new IllegalArgumentException("The forest pilot requires at least 12 slots, random subspaces and pure Poisson bagging.");
        }
        if (randomSubspacePoolOption.isSet()) {
            if (forestPool || treeHeavySubspacesOption.isSet() || minimumHats > 0) {
                throw new IllegalArgumentException("The ten RandomSubspaceHT pool has its own tree configuration.");
            }
            minimumExperts = Math.max(RANDOM_SUBSPACE_TREES, minimumExperts);
        }
        if (localTreeRenewalOption.isSet() && (!randomSubspacePoolOption.isSet()
                || backgroundExpertOption.isSet() || minorityF1RecoveryOption.isSet())) {
            throw new IllegalArgumentException("Local renewal requires the RandomSubspaceHT pool and its own recovery policy.");
        }
        if (boostPostDriftBufferOption.isSet()
                && (!boostTemporalMemoryOption.isSet() || boostPrevalenceWeightsOption.isSet())) {
            throw new IllegalArgumentException("The post-drift buffer requires temporal boosting without prevalence weighting.");
        }
        if (boostSgbtChallengerOption.isSet() && (!boostTemporalMemoryOption.isSet()
                || boostPostDriftBufferOption.isSet() || boostPrevalenceWeightsOption.isSet())) {
            throw new IllegalArgumentException("The SGBT challenger requires temporal boosting without other ablations.");
        }
        if ((boostPrevalenceWeightsOption.isSet() || boostTemporalMemoryOption.isSet())
                && !gradientBoostBranchOption.isSet()) {
            throw new IllegalArgumentException("Boosting training options require the boosting branch.");
        }
        if (gradientBoostBranchOption.isSet() && (!localTreeRenewalOption.isSet()
                || calibratedMinorityVotingOption.isSet() || stackedMinorityVotingOption.isSet()
                || minorityMarginGuardOption.isSet() || minorityMarginPrecisionOption.isSet()
                || minorityMarginValidationOption.isSet() || minorityMarginPostDriftOption.isSet())) {
            throw new IllegalArgumentException("Boosting requires local renewal and uses its own vote combination.");
        }
        stablePoolLimit = MAX_EXPERTS - (localTreeRenewalOption.isSet() ? GradientBoostBranch.CAPACITY : 0);
        if (minimumExperts > stablePoolLimit) {
            throw new IllegalArgumentException("The minimum exceeds the stable-branch capacity.");
        }
        minimumObservedExperts = maximumObservedExperts = minimumExperts;
        maximumActiveExperts = minimumExperts;
        minimumObservedSubspaceTrees = 0;
        treeTrials = localTreeRenewalOption.isSet() ? new ArrayList<>(MAX_TREE_CANDIDATES) : null;
        boostBranch = null;
        treeWarnings = treeDrifts = treeCandidates = treePromotions = weakTreesPruned = 0;
        if (roseVotingOption.isSet() && minorityF1VotingOption.isSet()) {
            throw new IllegalArgumentException("ROSE and CAPS minority F1 are separate voting rules.");
        }
        qWindowPosition = 0;
        qWindowUpdates = 0;
        pairedReplayCadence = 0;
        pairedReplayEvents = 0;
        background = null;
        shadowVote = null;
        backgroundStarted = backgroundPromoted = 0;
        backgroundPromotionEvents = backgroundJointPromotions = 0;
        rng = new Random(randomSeed);
        poissonRandom = adaptivePoissonBaggingOption.isSet() ? new Random(randomSeed) : null;
        poissonClassFrequency = null;
        targetedRecall = null;
        targetedReplayRandom = targetedPoissonReplayOption.isSet()
                ? new Random(randomSeed ^ 0x9E3779B97F4A7C15L) : null;
        poissonDraws = poissonWeight = 0;
        detector = new PageHinkley();
        voteCalibration = null;
        stackedVote = null;
        minorityF1Drift = null;
        recoveryBuffer = null;
        minorityF1Recoveries = 0;
        if (minorityF1RecoveryOption.isSet() && !randomSubspacePoolOption.isSet()) {
            throw new IllegalArgumentException("Minority F1 recovery requires the RandomSubspaceHT pool.");
        }
        if (stackedMinorityVotingOption.isSet() && (calibratedMinorityVotingOption.isSet()
                || minorityF1RecoveryOption.isSet())) {
            throw new IllegalArgumentException("Stacked voting must be evaluated with the reference CAPS adaptation.");
        }
        if ((calibratedMinorityVotingOption.isSet() || stackedMinorityVotingOption.isSet())
                && (minorityMarginGuardOption.isSet()
                || minorityMarginPrecisionOption.isSet() || minorityMarginValidationOption.isSet()
                || minorityMarginPostDriftOption.isSet())) {
            throw new IllegalArgumentException("Calibrated voting has its own minority vote adjustment.");
        }
        adaptiveEnabled = true;
        pending = null;
        initializeIfReady();
    }

    /** The reference pilot uses uniform replay during pretraining, then enables adaptation. */
    public void setAdaptiveReplayEnabled(boolean enabled) {
        adaptiveEnabled = enabled;
        if (adaptive != null && classes != 0) {
            adaptive.setEnabled(enabled);
        }
    }

    @Override
    public void setModelContext(InstancesHeader header) {
        if (header != null) {
            if (!header.classAttribute().isNominal() || header.numClasses() < 2) {
                throw new IllegalArgumentException("CAPS requires at least two nominal classes.");
            }
            for (int i = 0; i < header.numAttributes(); i++) {
                if (i != header.classIndex() && !header.attribute(i).isNumeric()) {
                    throw new IllegalArgumentException("CAPS requires numeric predictors.");
                }
            }
        }
        super.setModelContext(header);
        initializeIfReady();
    }

    @SuppressWarnings("unchecked")
    private void initializeIfReady() {
        if (getModelContext() == null || experts == null || classes != 0) {
            return;
        }
        classes = getModelContext().numClasses();
        inputs = getModelContext().numAttributes() - 1;
        if (forestModeOption.getChosenLabel().equals("specialists")) {
            pairwise = new PairwiseSpecialists(classes, randomSeed);
        }
        if (poissonRandom != null) {
            poissonClassFrequency = new double[classes];
            Arrays.fill(poissonClassFrequency, 1.0 / classes);
        }
        if (targetedReplayRandom != null) {
            targetedRecall = (Ring<Boolean>[]) new Ring<?>[classes];
            Arrays.setAll(targetedRecall, i -> new Ring<>(2 * TARGET_RECALL_WINDOW));
        }
        history = new Ring<>(PERIOD);
        byClass = (Ring<Sample>[]) new Ring<?>[classes];
        fallback = (ArrayList<Sample>[]) new ArrayList<?>[classes];
        resetClassBuffers();
        labelWindow = new Ring<>(PERIOD);
        counts = new int[classes];
        resetRecent();
        recall = new double[classes];
        bestRecall = new double[classes];
        Arrays.fill(recall, Double.NaN);
        Arrays.fill(bestRecall, Double.NaN);
        recallSupport = new long[classes];
        lastTrigger = new long[classes];
        doubleFaultPosition = replayDoubleFaultOption.isSet() || pruningDoubleFaultOption.isSet()
                ? new int[classes] : null;
        Arrays.fill(lastTrigger, -CLASS_COOLDOWN);
        mean = new double[inputs];
        m2 = new double[inputs];
        std = null;
        adaptive = new AdaptiveReplay(classes, randomSeed);
        adaptive.setEnabled(adaptiveEnabled);
        replayErrors = pairedErrorReplayOption.isSet() ? new ReplayError[classes][classes] : null;
        minorityMarginGuard = minorityMarginGuardOption.isSet() || minorityMarginPrecisionOption.isSet()
                || minorityMarginValidationOption.isSet() || minorityMarginPostDriftOption.isSet()
                ? new MinorityMarginGuard(classes, minorityMarginPrecisionOption.isSet(),
                        minorityMarginValidationOption.isSet(), minorityMarginPostDriftOption.isSet()) : null;
        if (calibratedMinorityVotingOption.isSet()) {
            voteCalibration = new MinorityVoteCalibration(classes);
        }
        if (minorityF1RecoveryOption.isSet()) {
            minorityF1Drift = new MinorityF1Drift(classes);
            recoveryBuffer = new Ring<>(PERIOD);
        }
        if (stackedMinorityVotingOption.isSet()) {
            stackedVote = new StackedMinorityVote(classes);
        }
        if (gradientBoostBranchOption.isSet()) {
            GradientBoostBranch.TrainingMode mode = GradientBoostBranch.TrainingMode.ORIGINAL;
            if (boostSgbtChallengerOption.isSet()) {
                mode = GradientBoostBranch.TrainingMode.SGBT_CHALLENGER;
            } else if (boostPostDriftBufferOption.isSet()) {
                mode = GradientBoostBranch.TrainingMode.POST_DRIFT_BUFFER;
            } else if (boostPrevalenceWeightsOption.isSet() && boostTemporalMemoryOption.isSet()) {
                mode = GradientBoostBranch.TrainingMode.TEMPORAL_PREVALENCE;
            } else if (boostPrevalenceWeightsOption.isSet()) {
                mode = GradientBoostBranch.TrainingMode.PREVALENCE_WEIGHTS;
            } else if (boostTemporalMemoryOption.isSet()) {
                mode = GradientBoostBranch.TrainingMode.TEMPORAL;
            }
            boostBranch = new GradientBoostBranch(inputs, classes, randomSeed, mode);
            boostBranch.initializeSgbt(getModelContext());
        }
        boolean treeHeavy = treeHeavySubspacesOption.isSet();
        Kind[] initial = alternativeExpertsOption.isSet() ? ALTERNATIVE_INITIAL
                : treeHeavy ? TREE_HEAVY_INITIAL : INITIAL;
        if (randomSubspacePoolOption.isSet()) {
            initial = new Kind[Math.max(minimumExperts, RANDOM_SUBSPACE_TREES + 1)];
            Arrays.fill(initial, 0, RANDOM_SUBSPACE_TREES, Kind.RANDOM_SUBSPACE_HT);
            Arrays.fill(initial, RANDOM_SUBSPACE_TREES, initial.length, Kind.NAIVE_BAYES);
        } else if (forestPool) {
            initial = new Kind[minimumExperts];
            Arrays.fill(initial, Kind.HAT);
        } else if (nbOnlyCompanionsOption.isSet()) {
            initial = TREE_HEAVY_INITIAL.clone();
            for (int i = 0; i < initial.length; i++) {
                if (initial[i] != Kind.HAT) {
                    initial[i] = Kind.NAIVE_BAYES;
                }
            }
        } else if (nbKnnExpertsOption.isSet()) {
            initial = ALTERNATIVE_INITIAL.clone();
            initial[1] = Kind.LDA;
        } else if (singleExpertReplacement != null) {
            initial = initial.clone();
            initial[singleExpertReplacement.isAnchor() ? 1 : 2] = singleExpertReplacement;
        }
        for (Kind kind : initial) {
            experts.add(new Expert(kind));
        }
        while (experts.size() < minimumExperts) {
            experts.add(new Expert(treeHeavy ? Kind.HAT : Kind.PERCEPTRON));
        }
        minimumObservedHats = count(Kind.HAT);
        minimumObservedSubspaceTrees = count(Kind.RANDOM_SUBSPACE_HT);
        if (randomSubspacePoolOption.isSet()) {
            minimumObservedExperts = maximumObservedExperts = maximumActiveExperts = poolSize();
        }
    }

    @Override
    public double[] getVotesForInstance(Instance instance) {
        pending = collectVotes(features(instance), instance, null);
        double[] scores = (pending.boostPrediction() == null
                ? pending.ensemble() : pending.boostPrediction().activeScores()).clone();
        if (voteCalibration != null && adaptiveEnabled) {
            voteCalibration.adjust(scores, argmax(counts));
        }
        if (minorityMarginGuard != null && adaptiveEnabled) {
            int winner = argmax(scores);
            int promoted = minorityMarginGuard.proposedClass(scores, winner, argmax(counts));
            if (promoted >= 0) {
                double winnerScore = scores[winner];
                scores[winner] = scores[promoted];
                scores[promoted] = winnerScore == scores[winner] ? Math.nextUp(winnerScore) : winnerScore;
            }
        }
        return stackedVote != null && adaptiveEnabled ? stackedVote.votes(scores) : scores;
    }

    double[] stageControlledVotes(Instance instance, double[][] votes) {
        if (votes.length != experts.size()) {
            throw new IllegalArgumentException("Expected one vote row per active expert.");
        }
        pending = collectVotes(features(instance), instance, votes);
        return pending.ensemble().clone();
    }

    private double[] features(Instance instance) {
        if (classes == 0) {
            throw new IllegalStateException("Set the model context and prepare CAPS before use.");
        }
        double[] x = new double[inputs];
        for (int i = 0; i < inputs; i++) {
            x[i] = instance.valueInputAttribute(i);
            if (!Double.isFinite(x[i])) {
                throw new IllegalArgumentException("CAPS requires finite numeric predictors.");
            }
        }
        return x;
    }

    private Votes collectVotes(double[] x, Instance instance, double[][] controlledVotes) {
        Expert[] sources = experts.toArray(Expert[]::new);
        int[] predictions = new int[sources.length];
        Arrays.fill(predictions, -1);
        double[] scores = new double[classes];
        double[] totals = new double[classes];
        int majority = minorityF1VotingOption.isSet() ? argmax(counts) : -1;
        int renewals = treeTrials == null ? 0 : treeTrials.size();
        double[][] renewedScores = renewals == 0 ? null : new double[renewals][];
        double[][] renewedTotals = renewals == 0 ? null : new double[renewals][];
        int[] renewedPredictions = renewals == 0 ? null : new int[renewals];
        for (int i = 0; i < renewals; i++) {
            renewedScores[i] = new double[classes];
            renewedTotals[i] = new double[classes];
        }
        BackgroundTrial trial = background;
        int alternatives = trial == null ? 0 : trial.evaluations().length;
        double[][] trialScores = trial == null ? null : new double[alternatives][classes];
        double[][] trialTotals = trial == null ? null : new double[alternatives][classes];
        int[] trialExpertPredictions = trial == null ? null : new int[trial.candidates().size()];
        if (trial != null) {
            Arrays.fill(trialExpertPredictions, -1);
        }
        for (int i = 0; i < sources.length; i++) {
            Expert expert = sources[i];
            double[] votes = controlledVotes == null ? expert.votes(x, instance) : controlledVotes[i];
            predictions[i] = addVotes(expert, votes, scores, totals, majority);
            for (int j = 0; j < renewals; j++) {
                TreeTrial renewal = treeTrials.get(j);
                if (expert == renewal.incumbent()) {
                    double[] candidateVotes = renewal.candidate().votes(x, instance);
                    Expert votingExpert = roseVotingOption.isSet() ? renewal.candidate() : expert;
                    renewedPredictions[j] = addVotes(votingExpert, candidateVotes,
                            renewedScores[j], renewedTotals[j], majority);
                } else {
                    addVotes(expert, votes, renewedScores[j], renewedTotals[j], majority);
                }
            }
            if (trial != null) {
                int position = trial.displaced().indexOf(expert);
                double[] candidateVotes = position >= 0 ? trial.candidates().get(position).votes(x, instance) : null;
                for (int mask = 1; mask < alternatives; mask++) {
                    if (position >= 0 && (mask & (1 << position)) != 0) {
                        Expert votingExpert = roseVotingOption.isSet() ? trial.candidates().get(position) : expert;
                        trialExpertPredictions[position] = addVotes(votingExpert, candidateVotes,
                                trialScores[mask], trialTotals[mask], majority);
                    } else {
                        addVotes(expert, votes, trialScores[mask], trialTotals[mask], majority);
                    }
                }
            }
        }
        shadowVote = null;
        if (trial != null) {
            int[] predictionsByMask = new int[alternatives];
            for (int mask = 1; mask < alternatives; mask++) {
                normalizeVotes(trialScores[mask], trialTotals[mask]);
                predictionsByMask[mask] = argmax(trialScores[mask]);
            }
            shadowVote = new ShadowVote(trial, predictionsByMask, trialExpertPredictions);
        }
        normalizeVotes(scores, totals);
        PairwiseSpecialists.Prediction pairPrediction = null;
        if (pairwise != null) {
            pairPrediction = pairwise.predict(x, argmax(scores), scores);
            pairwise.adjust(scores, pairPrediction);
        }
        List<TreeComparison> comparisons = renewals == 0 ? List.of() : new ArrayList<>(renewals);
        for (int i = 0; i < renewals; i++) {
            normalizeVotes(renewedScores[i], renewedTotals[i]);
            comparisons.add(new TreeComparison(treeTrials.get(i), argmax(renewedScores[i]), renewedPredictions[i]));
        }
        GradientBoostBranch.Prediction boosted = boostBranch == null || !adaptiveEnabled
                ? null : boostBranch.predict(x, scores, instance);
        return new Votes(x, sources, predictions, scores, pairPrediction, comparisons, boosted);
    }

    private int addVotes(Expert expert, double[] votes, double[] scores, double[] totals, int majority) {
        if (votes == null) {
            return -1;
        }
        double sum = 0;
        for (int c = 0; c < Math.min(classes, votes.length); c++) {
            sum += votes[c];
        }
        if (roseVotingOption.isSet()) {
            if (!Double.isFinite(sum) || sum <= 0) {
                return votes.length == 0 ? 0 : argmax(votes);
            }
            double quality = expert.roseQuality.weight();
            for (int c = 0; c < Math.min(classes, votes.length); c++) {
                double probability = votes[c] / sum;
                scores[c] += quality * probability;
                totals[c] += probability;
            }
            return argmax(votes);
        }
        if (!Double.isFinite(sum) || sum <= 0) {
            // scikit-multiflow's empty tree returns zero votes and predicts zero.
            if (expert.kind != Kind.HAT || sum != 0) {
                return -1;
            }
            for (int c = 0; c < classes; c++) {
                totals[c] += expert.voteWeight(c, majority);
            }
            return 0;
        }
        for (int c = 0; c < classes; c++) {
            double weight = expert.voteWeight(c, majority);
            totals[c] += weight;
            if (c < votes.length) {
                scores[c] += weight * votes[c] / sum;
            }
        }
        return argmax(votes);
    }

    private void normalizeVotes(double[] scores, double[] totals) {
        double sum = 0;
        if (roseVotingOption.isSet()) {
            for (double score : scores) {
                sum += score;
            }
            if (sum == 0) {
                for (int c = 0; c < classes; c++) {
                    scores[c] = totals[c];
                    sum += scores[c];
                }
            }
        } else {
            for (int c = 0; c < classes; c++) {
                if (totals[c] > 0) {
                    scores[c] /= totals[c];
                }
                sum += scores[c];
            }
        }
        if (sum > 0) {
            for (int c = 0; c < classes; c++) {
                scores[c] /= sum;
            }
        }
    }

    @Override
    public void trainOnInstanceImpl(Instance instance) {
        double[] x = features(instance);
        int label = (int) instance.classValue();
        int previousMajority = minorityMarginGuard != null || voteCalibration != null ? argmax(counts) : -1;
        Votes votes = pending;
        pending = null;
        if (votes != null && Arrays.equals(votes.features(), x)) {
            cacheHits++;
        } else {
            votes = collectVotes(x, instance, null);
        }

        double[] scores = votes.ensemble();
        if (voteCalibration != null && adaptiveEnabled) {
            scores = scores.clone();
            voteCalibration.adjust(scores, previousMajority);
        }
        int prediction = argmax(scores);
        Sample sample = new Sample(x, label, instance.weight());
        history.add(sample);
        byClass[label].add(sample);
        Integer evicted = labelWindow.add(label);
        counts[label]++;
        if (evicted != null) {
            counts[evicted]--;
        }
        updateFeatureMoments(x);

        boolean correct = label == prediction;
        int majority = argmax(counts);
        double ratio = imbalanceRatio(majority);
        updateRecent(label, correct);
        updateRecall(label, correct, votes);
        if (doubleFaultPosition != null) {
            observeDoubleFault(label, votes);
        }

        boolean drifted = detector.update(correct);
        if (drifted) {
            background = null;
            if (treeTrials == null) {
                addExpert(balancedHistory());
            } else if (adaptiveEnabled) {
                renewAfterGlobalAlarm(label);
            }
            handleDrift(sample, majority, correct);
        } else if (!recoverMinority(label, prediction, majority)) {
            checkMinorityTrigger(label, majority, ratio);
        }
        if (minorityF1Drift != null && adaptiveEnabled) {
            if (drifted) {
                minorityF1Drift.clearEvidence();
                recoveryBuffer = new Ring<>(PERIOD);
            }
            recoveryBuffer.add(new RecentPrediction(sample, prediction));
        }
        if (voteCalibration != null && adaptiveEnabled) {
            voteCalibration.observe(votes.ensemble(), label, previousMajority, prediction, drifted);
        }
        if (stackedVote != null && adaptiveEnabled) {
            stackedVote.observe(votes.ensemble(), label, majority, counts, drifted);
        }
        if (roseVotingOption.isSet() && sample.weight() > 0) {
            for (int i = 0; i < votes.experts().length; i++) {
                votes.experts()[i].roseQuality.observe(label, Math.max(0, votes.predictions()[i]));
            }
        }
        updateWeights(votes, label, label != majority, ratio);
        double baggingRate = poissonClassFrequency == null ? 0.0 : poissonRate(label);
        for (Expert expert : experts) {
            if (poissonClassFrequency != null && !expert.kind.isAnchor()) {
                trainPoisson(expert, sample, instance, baggingRate);
            } else {
                expert.train(sample, instance);
            }
            if (expert.kind == Kind.LDA) {
                ldaUpdates++;
            } else if (expert.kind == Kind.LOGISTIC_SGD) {
                logisticUpdates++;
            }
        }
        if (poissonClassFrequency == null) {
            replay(majority, ratio, sample.weight());
        } else if (targetedRecall != null && adaptiveEnabled) {
            targetedRecall[label].add(correct);
            if ((seen + 1) % TARGET_REPLAY_INTERVAL == 0) {
                replayDecliningMinority(majority, label);
            }
        }
        if (replayErrors != null && adaptiveEnabled && !drifted && !correct) {
            replayErrors[label][prediction] = new ReplayError(sample, seen);
        }
        if (pairwise != null) {
            pairwise.train(votes.pairPrediction(), label, prediction, x, sample.weight());
            if (drifted && pairwise.resetAfterDrift()) {
                pairwiseRetired++;
            }
        }
        if (treeTrials != null && adaptiveEnabled) {
            advanceTreeRenewal(votes, sample, instance, prediction, majority, baggingRate);
        }
        if (boostBranch != null) {
            if (drifted && adaptiveEnabled) {
                boostBranch.observeDrift(seen);
            }
            boostBranch.observe(x, label, sample.weight(), prediction, votes.boostPrediction(), majority,
                    seen, adaptiveEnabled);
            boostBranch.trainSgbt(instance);
        }
        cleanPool();
        if (treeTrials != null && weakTreePruningOption.isSet()) {
            treeTrials.removeIf(trial -> !experts.contains(trial.incumbent()));
        }
        int activeExperts = poolSize() + (boostBranch == null ? 0 : boostBranch.activeCount());
        maximumActiveExperts = Math.max(maximumActiveExperts, activeExperts);
        if (activeExperts > MAX_EXPERTS) {
            throw new IllegalStateException("Exceeded the active expert budget.");
        }
        if (pairwise != null && adaptiveEnabled && (seen + 1) % PERIOD == 0) {
            recruitPairwise();
        }
        advanceBackground(sample, instance, prediction);
        minimumObservedExperts = Math.min(minimumObservedExperts, poolSize());
        maximumObservedExperts = Math.max(maximumObservedExperts, poolSize());
        if (minimumHats > 0) {
            minimumObservedHats = Math.min(minimumObservedHats, count(Kind.HAT));
        }
        if (randomSubspacePoolOption.isSet()) {
            int trees = count(Kind.RANDOM_SUBSPACE_HT);
            minimumObservedSubspaceTrees = Math.min(minimumObservedSubspaceTrees, trees);
            if (trees != RANDOM_SUBSPACE_TREES || count(Kind.NAIVE_BAYES) == 0 || poolSize() > MAX_EXPERTS) {
                throw new IllegalStateException("The pool must maintain ten RandomSubspaceHT trees and at least one Naive Bayes expert.");
            }
        }
        if (singleExpertReplacement != null && count(singleExpertReplacement) != 1) {
            throw new IllegalStateException("The pool must contain exactly one replacement expert.");
        }
        if (missingNbKnn()) {
            throw new IllegalStateException("The pool must contain both Naive Bayes and kNN.");
        }
        adaptive.observe(label, prediction);
        if (minorityMarginGuard != null && adaptiveEnabled) {
            minorityMarginGuard.observe(votes.ensemble(), prediction, previousMajority, label, drifted);
        }
        seen++;
        if (postDrift > 0) {
            postDrift--;
        }
    }

    private void renewAfterGlobalAlarm(int currentLabel) {
        Expert weakest = null;
        for (Expert expert : experts) {
            if (canStartTreeTrial(expert) && (weakest == null || expert.meanRecall() < weakest.meanRecall())) {
                weakest = expert;
            }
        }
        if (weakest != null) {
            startTreeTrial(weakest, currentLabel);
        }
    }

    private boolean canStartTreeTrial(Expert incumbent) {
        return treeTrials.size() < MAX_TREE_CANDIDATES && incumbent.warning != null
                && incumbent.age >= TREE_WARNING_WARMUP && seen >= incumbent.nextTreeTrial
                && treeTrials.stream().noneMatch(t -> t.incumbent() == incumbent);
    }

    private void startTreeTrial(Expert incumbent, int currentLabel) {
        Expert candidate = new Expert(Kind.RANDOM_SUBSPACE_HT);
        var warm = new ArrayList<Sample>();
        for (int c = 0; c < classes; c++) {
            Ring<Sample> samples = byClass[c];
            int end = samples.size() - (currentLabel == c ? 1 : 0);
            for (int i = Math.max(0, end - WARM_START_PER_CLASS); i < end; i++) {
                warm.add(samples.get(i));
            }
        }
        var draws = new Random(randomSeed ^ (candidate.id * 0x9E3779B97F4A7C15L));
        Collections.shuffle(warm, draws);
        warmStart(candidate, warm);
        treeTrials.add(new TreeTrial(incumbent, candidate, new PairedF1Evidence(classes), draws));
        treeCandidates++;
    }

    private void advanceTreeRenewal(Votes votes, Sample sample, Instance instance,
            int prediction, int majority, double baggingRate) {
        int label = sample.label();
        for (TreeComparison comparison : votes.treeComparisons()) {
            TreeTrial trial = comparison.trial();
            if (!treeTrials.contains(trial)) {
                continue;
            }
            Expert candidate = trial.candidate();
            int candidatePrediction = comparison.candidatePrediction();
            if (candidate.roseQuality != null && sample.weight() > 0) {
                candidate.roseQuality.observe(label, Math.max(0, candidatePrediction));
            }
            if (candidate.voteTruePositives != null) {
                candidate.observeVote(label, candidatePrediction);
            }
            double recall = candidate.recall[label];
            candidate.recall[label] = Double.isNaN(recall) ? (candidatePrediction == label ? 1 : 0)
                    : 0.99 * recall + (candidatePrediction == label ? 0.01 : 0);
            int k = poissonClassFrequency == null ? 1 : MiscUtils.poisson(baggingRate, trial.draws());
            if (k > 0) {
                Instance weighted = instance.copy();
                weighted.setWeight(sample.weight() * k);
                candidate.train(sample, weighted);
            }
            trial.evidence().observe(label, prediction, comparison.alternative());
            if (trial.evidence().rows() < TREE_TRIAL_ROWS) {
                continue;
            }
            Expert incumbent = trial.incumbent();
            int position = experts.indexOf(incumbent);
            if (position >= 0 && trial.evidence().improves(majority, 20, false)) {
                System.arraycopy(incumbent.logWeight, 0, candidate.logWeight, 0, classes);
                candidate.age = TREE_TRIAL_ROWS;
                candidate.nextTreeTrial = seen + TREE_RETRY_COOLDOWN;
                experts.set(position, candidate);
                treePromotions++;
                addedExperts++;
                removedExperts++;
            }
            incumbent.nextTreeTrial = seen + TREE_RETRY_COOLDOWN;
            treeTrials.remove(trial);
        }
        for (int i = 0; i < votes.experts().length; i++) {
            Expert tree = votes.experts()[i];
            if (tree.warning == null || votes.predictions()[i] < 0 || !experts.contains(tree)) {
                continue;
            }
            double error = votes.predictions()[i] == label ? 0 : 1;
            double prior = tree.warning.getEstimation();
            boolean warned = tree.warning.setInput(error) && tree.warning.getEstimation() > prior;
            double previousDrift = tree.drift.getEstimation();
            boolean drifted = tree.drift.setInput(error) && tree.drift.getEstimation() > previousDrift;
            treeWarnings += warned ? 1 : 0;
            treeDrifts += drifted ? 1 : 0;
            if (drifted && boostBranch != null) {
                boostBranch.observeTreeDrift(tree.id, seen);
            }
            if ((warned || drifted) && canStartTreeTrial(tree)) {
                startTreeTrial(tree, label);
            }
        }
    }

    private boolean recoverMinority(int label, int prediction, int majority) {
        if (minorityF1Drift == null || !adaptiveEnabled) {
            return false;
        }
        int target = minorityF1Drift.observe(label, prediction, majority, seen);
        if (target < 0) {
            return false;
        }

        boolean[] protectedExperts = protectedExperts();
        Expert weakest = null;
        for (int i = 0; i < experts.size(); i++) {
            Expert candidate = experts.get(i);
            if (!protectedExperts[i] && candidate.kind == Kind.RANDOM_SUBSPACE_HT
                    && (weakest == null || candidate.recallForRank(target) < weakest.recallForRank(target))) {
                weakest = candidate;
            }
        }
        if (weakest == null) {
            return false;
        }

        List<Sample> batch = recoveryWarmStart(target, label);
        if (batch.isEmpty()) {
            return false;
        }
        Expert expert = replacement(weakest);
        warmStart(expert, batch);
        experts.remove(weakest);
        experts.add(expert);
        addedExperts++;
        removedExperts++;
        minorityF1Recoveries++;
        minorityF1Drift.recovered(target, seen);
        lastTrigger[target] = seen;
        bestRecall[target] = recall[target];
        return true;
    }

    private List<Sample> recoveryWarmStart(int target, int currentLabel) {
        Ring<Sample> positives = byClass[target];
        int end = positives.size() - (currentLabel == target ? 1 : 0);
        List<Sample> easyNegatives = new ArrayList<>();
        List<Sample> hardNegatives = new ArrayList<>();
        for (int i = 0; i < recoveryBuffer.size(); i++) {
            RecentPrediction observation = recoveryBuffer.get(i);
            if (observation.sample().label() != target) {
                (observation.predicted() == target ? hardNegatives : easyNegatives).add(observation.sample());
            }
        }
        int pairs = Math.min(WARM_START_PER_CLASS,
                Math.min(end, easyNegatives.size() + hardNegatives.size()));
        if (pairs < 12) {
            return List.of();
        }
        // Reserve half the negative slots for recent false alarms when both pools have enough data.
        int hard = Math.min(hardNegatives.size(), Math.max(pairs / 2, pairs - easyNegatives.size()));
        Random recoveryRandom = new Random(randomSeed ^ seen ^ (long) target << 32);
        List<Sample> batch = new ArrayList<>(2 * pairs);
        for (int i = end - pairs; i < end; i++) {
            batch.add(positives.get(i));
        }
        sampleWithoutReplacement(hardNegatives, hard, batch, recoveryRandom);
        sampleWithoutReplacement(easyNegatives, pairs - hard, batch, recoveryRandom);
        Collections.shuffle(batch, recoveryRandom);
        return batch;
    }

    private void checkMinorityTrigger(int label, int majority, double ratio) {
        if (label == majority || recallSupport[label] < 30
                || seen - lastTrigger[label] < CLASS_COOLDOWN
                || recall[label] > bestRecall[label] - 0.10) {
            return;
        }
        if (majorityRecall(majority) < criticalRecall(ratio)) {
            return;
        }
        if (addExpert(classWarmStart(label))) {
            lastTrigger[label] = seen;
            bestRecall[label] = recall[label];
            if (backgroundExpertOption.isSet() && adaptiveEnabled && background == null
                    && experts.size() < MAX_EXPERTS) {
                startBackground(label);
            }
        }
    }

    private void startBackground(int target) {
        boolean[] protectedExperts = protectedExperts();
        var choices = new ArrayList<Expert>();
        for (int i = 0; i < experts.size(); i++) {
            Expert expert = experts.get(i);
            if (!protectedExperts[i] && expert.kind == Kind.PERCEPTRON) {
                choices.add(expert);
            }
        }
        choices.sort(Comparator.comparingDouble(Expert::meanRecall));
        int count = Math.min(choices.size(), Math.min(backgroundExpertCountOption.getValue(),
                MAX_EXPERTS - experts.size()));
        if (count == 0) {
            return;
        }
        var candidates = new ArrayList<Expert>(count);
        for (int i = 0; i < count; i++) {
            Expert candidate = new Expert(Kind.PERCEPTRON, -1);
            long seed = randomSeed ^ seen ^ target;
            warmStart(candidate, classWarmStart(target, new Random(seed + i * 0x9E3779B97F4A7C15L)));
            candidates.add(candidate);
        }
        var evaluations = new BackgroundExpertEvaluation[1 << count];
        for (int mask = 1; mask < evaluations.length; mask++) {
            evaluations[mask] = new BackgroundExpertEvaluation(classes, target);
        }
        background = new BackgroundTrial(new ArrayList<>(choices.subList(0, count)), candidates, evaluations);
        backgroundStarted += count;
    }

    private void advanceBackground(Sample sample, Instance instance, int prediction) {
        ShadowVote observed = shadowVote;
        shadowVote = null;
        if (background == null) {
            return;
        }
        BackgroundTrial trial = background;
        int eligible = 0;
        int count = trial.candidates().size();
        int[] indexes = new int[count];
        for (int i = 0; i < count; i++) {
            indexes[i] = experts.indexOf(trial.displaced().get(i));
            if (indexes[i] >= 0) {
                eligible |= 1 << i;
            }
        }
        if (eligible == 0 || experts.size() + Integer.bitCount(eligible) > MAX_EXPERTS) {
            background = null;
            return;
        }
        if (observed != null && observed.trial() == trial) {
            int valid = eligible;
            for (int i = 0; i < count; i++) {
                if (observed.expertPredictions()[i] < 0) {
                    valid &= ~(1 << i);
                } else {
                    Expert candidate = trial.candidates().get(i);
                    if (candidate.roseQuality != null && sample.weight() > 0) {
                        candidate.roseQuality.observe(sample.label(), observed.expertPredictions()[i]);
                    }
                    candidate.recall[sample.label()] = ema(candidate.recall[sample.label()],
                            observed.expertPredictions()[i] == sample.label());
                }
            }
            for (int mask = 1; mask < trial.evaluations().length; mask++) {
                if ((mask & valid) == mask) {
                    trial.evaluations()[mask].observe(sample.label(), prediction, observed.replacementPredictions()[mask]);
                }
            }
        }
        for (int i = 0; i < count; i++) {
            if (indexes[i] >= 0) {
                trial.candidates().get(i).train(sample, instance);
            }
        }
        BackgroundExpertEvaluation clock = trial.evaluations()[Integer.lowestOneBit(eligible)];
        if (!clock.ready() && !clock.expired()) {
            return;
        }
        boolean[] protectedExperts = protectedExperts();
        for (int i = 0; i < count; i++) {
            if (indexes[i] >= 0 && protectedExperts[indexes[i]]) {
                eligible &= ~(1 << i);
            }
        }
        int selected = BackgroundExpertEvaluation.bestMask(trial.evaluations(), eligible,
                backgroundTargetF1Option.isSet());
        for (int i = 0; i < count; i++) {
            if ((selected & (1 << i)) != 0) {
                Expert candidate = trial.candidates().get(i);
                System.arraycopy(trial.displaced().get(i).logWeight, 0, candidate.logWeight, 0, classes);
                candidate.id = nextExpertId++;
                experts.set(indexes[i], candidate);
                backgroundPromoted++;
            }
        }
        if (selected != 0) {
            backgroundPromotionEvents++;
            backgroundJointPromotions += Integer.bitCount(selected) > 1 ? 1 : 0;
        }
        background = null;
    }

    private void updateRecall(int label, boolean correct, Votes votes) {
        recall[label] = ema(recall[label], correct);
        bestRecall[label] = Double.isNaN(bestRecall[label])
                ? recall[label] : Math.max(bestRecall[label], recall[label]);
        recallSupport[label]++;
        for (int i = 0; i < votes.experts().length; i++) {
            int predicted = votes.predictions()[i];
            if (predicted >= 0) {
                Expert expert = votes.experts()[i];
                expert.recall[label] = ema(expert.recall[label], predicted == label);
            }
        }
    }

    private static double ema(double previous, boolean correct) {
        double outcome = correct ? 1 : 0;
        return Double.isNaN(previous) ? outcome : 0.99 * previous + (1 - 0.99) * outcome;
    }

    private void updateWeights(Votes votes, int label, boolean minority, double ratio) {
        double reward = minority ? interpolate(ratio, 0.12, 0.20) : interpolate(ratio, 0.10, 0.08);
        double penalty = minority ? 0.04 : 0.03;
        double up = Math.log1p(BETA * reward);
        double down = Math.log1p(-BETA * penalty);
        // Use the expert that emitted each vote, even if pruning changed the pool indices.
        for (int i = 0; i < votes.experts().length; i++) {
            int predicted = votes.predictions()[i];
            Expert expert = votes.experts()[i];
            if (expert.voteTruePositives != null) {
                expert.observeVote(label, predicted);
            }
            if (predicted >= 0) {
                expert.logWeight[predicted] += predicted == label ? up : down;
            }
        }
        for (Expert expert : experts) {
            expert.age++;
        }
        if (ddcwDiversityOption.isSet() && adaptiveEnabled) {
            observeQDiversity(votes, label);
        }
        for (int c = 0; c < classes; c++) {
            double max = Double.NEGATIVE_INFINITY;
            for (Expert expert : experts) {
                max = Math.max(max, expert.logWeight[c]);
            }
            for (Expert expert : experts) {
                expert.logWeight[c] -= max;
            }
        }
    }

    private void observeQDiversity(Votes votes, int label) {
        for (int i = 0; i < votes.experts().length; i++) {
            votes.experts()[i].qHistory.observe(qWindowPosition, votes.predictions()[i], label);
        }
        if (++qWindowPosition < QDiversityHistory.WINDOW) {
            return;
        }
        int count = experts.size();
        double[] totals = new double[count];
        for (int i = 0; i < count; i++) {
            for (int j = i + 1; j < count; j++) {
                double q = experts.get(i).qHistory.qWith(experts.get(j).qHistory);
                totals[i] += q;
                totals[j] += q;
            }
        }
        // The reference divides each expert's sum by all unordered pairs in
        // the pool. Newly added experts have no votes for earlier positions.
        int pairs = count * (count - 1) / 2;
        for (int i = 0; i < count; i++) {
            Expert expert = experts.get(i);
            double logMultiplier = Math.log1p(-totals[i] / pairs);
            for (int c = 0; c < classes; c++) {
                expert.logWeight[c] += logMultiplier;
            }
            expert.qHistory.clear();
        }
        qWindowPosition = 0;
        qWindowUpdates++;
    }

    private double imbalanceRatio(int majority) {
        int min = counts[majority];
        for (int count : counts) {
            if (count > 0) {
                min = Math.min(min, count);
            }
        }
        return (double) counts[majority] / min;
    }

    private static double interpolate(double ratio, double lo, double hi) {
        double position = Math.max(0, Math.min(1, (ratio - 3) / 5));
        return lo + position * (hi - lo);
    }

    private static double criticalRecall(double ratio) {
        return interpolate(ratio, 0.55, 0.25);
    }

    private void resetRecent() {
        recent = new Ring<>(PERIOD);
        recentSupport = new int[classes];
        recentCorrect = new int[classes];
    }

    private void updateRecent(int label, boolean correct) {
        Outcome evicted = recent.add(new Outcome(label, correct));
        recentSupport[label]++;
        if (correct) {
            recentCorrect[label]++;
        }
        if (evicted != null) {
            recentSupport[evicted.label()]--;
            if (evicted.correct()) {
                recentCorrect[evicted.label()]--;
            }
        }
    }

    private double majorityRecall(int majority) {
        if (recent.size() < 100 || recentSupport[majority] == 0) {
            return Double.NaN;
        }
        return (double) recentCorrect[majority] / recentSupport[majority];
    }

    private void resetClassBuffers() {
        for (int c = 0; c < classes; c++) {
            byClass[c] = new Ring<>(300);
        }
    }

    private void handleDrift(Sample current, int majority, boolean correct) {
        driftAlarms++;
        driftPoints.add(seen);
        if (targetedRecall != null) {
            Arrays.setAll(targetedRecall, i -> new Ring<>(2 * TARGET_RECALL_WINDOW));
        }
        if (replayErrors != null) {
            for (ReplayError[] errors : replayErrors) {
                Arrays.fill(errors, null);
            }
            pairedReplayCadence = 0;
        }
        if (doubleFaultPosition != null) {
            Arrays.fill(doubleFaultPosition, 0);
            for (Expert expert : experts) {
                if (expert.doubleFault != null) {
                    Arrays.fill(expert.doubleFault, null);
                }
            }
        }
        postDrift = POST_DRIFT_COOLDOWN;
        for (int c = 0; c < classes; c++) {
            fallback[c] = null;
            if (c == majority || counts[c] == 0) {
                continue;
            }
            Ring<Sample> buffer = byClass[c];
            int end = buffer.size() - (current.label() == c ? 1 : 0);
            if (end > 0) {
                fallback[c] = new ArrayList<>(5);
                for (int i = Math.max(0, end - 5); i < end; i++) {
                    fallback[c].add(buffer.get(i));
                }
            }
        }
        resetClassBuffers();
        byClass[current.label()].add(current);
        history = new Ring<>(PERIOD);
        history.add(current);
        resetRecent();
        updateRecent(current.label(), correct);
        adaptive.clear();
    }

    private Expert replacement(Expert departing) {
        if (randomSubspacePoolOption.isSet()) {
            int remaining = count(Kind.RANDOM_SUBSPACE_HT);
            if (departing != null && departing.kind == Kind.RANDOM_SUBSPACE_HT) {
                remaining--;
            }
            return new Expert(remaining < RANDOM_SUBSPACE_TREES ? Kind.RANDOM_SUBSPACE_HT : Kind.NAIVE_BAYES);
        }
        if (forestPool) {
            return new Expert(Kind.HAT);
        }
        int hats = count(Kind.HAT);
        if (minimumHats > 0 && departing != null && departing.kind == Kind.HAT) {
            hats--;
        }
        if (hats < Math.max(2, minimumHats)) {
            return new Expert(Kind.HAT);
        }
        if (nbOnlyCompanionsOption.isSet()) {
            return new Expert(Kind.NAIVE_BAYES);
        }
        if (needsReplaySpecialist(departing)) {
            return new Expert(singleExpertReplacement);
        }
        if (!alternativeExpertsOption.isSet() && !nbKnnExpertsOption.isSet()) {
            return new Expert(Kind.PERCEPTRON);
        }
        int bayes = count(Kind.NAIVE_BAYES);
        int neighbors = count(Kind.NEAREST_NEIGHBORS);
        if (departing != null && departing.kind == Kind.NAIVE_BAYES) {
            bayes--;
        } else if (departing != null && departing.kind == Kind.NEAREST_NEIGHBORS) {
            neighbors--;
        }
        return new Expert(bayes <= neighbors ? Kind.NAIVE_BAYES : Kind.NEAREST_NEIGHBORS);
    }

    private boolean needsReplaySpecialist(Expert departing) {
        return singleExpertReplacement != null && !singleExpertReplacement.isAnchor()
                && count(singleExpertReplacement) == (departing != null && departing.kind == singleExpertReplacement ? 1 : 0);
    }

    private boolean missingNbKnn() {
        return nbKnnExpertsOption.isSet() && (count(Kind.NAIVE_BAYES) == 0 || count(Kind.NEAREST_NEIGHBORS) == 0);
    }

    private boolean addExpert(List<Sample> warmStart) {
        Expert drop = null;
        if (poolSize() == stablePoolLimit) {
            boolean[] protection = protectedExperts();
            for (int i = 0; i < experts.size(); i++) {
                Expert candidate = experts.get(i);
                if (!protection[i] && (drop == null || candidate.meanRecall() < drop.meanRecall())) {
                    drop = candidate;
                }
            }
            if (drop == null) {
                return false;
            }
            if (pruningDoubleFaultOption.isSet() && adaptiveEnabled) {
                drop = redundantReplacement(drop, protection, null, null);
            }
        }
        Expert expert = replacement(drop);
        warmStart(expert, warmStart);
        if (drop != null) {
            experts.remove(drop);
            removedExperts++;
        }
        experts.add(expert);
        addedExperts++;
        return true;
    }

    private boolean[] protectedExperts() {
        boolean[] protectedExpert = new boolean[experts.size()];
        int bestBayes = -1;
        for (int i = 0; i < experts.size(); i++) {
            Expert expert = experts.get(i);
            protectedExpert[i] = expert.age < GRACE || expert.kind.isAnchor()
                    || (forestPool && expert.subspace == null)
                    || (treeTrials != null && expert.kind == Kind.RANDOM_SUBSPACE_HT
                        && !weakTreePruningOption.isSet());
            if (randomSubspacePoolOption.isSet() && expert.kind == Kind.NAIVE_BAYES
                    && (bestBayes < 0 || expert.meanRecall() > experts.get(bestBayes).meanRecall())) {
                bestBayes = i;
            }
        }
        if (bestBayes >= 0) {
            protectedExpert[bestBayes] = true;
        }
        for (int c = 0; c < classes; c++) {
            int best = -1;
            double recallBest = Double.NEGATIVE_INFINITY;
            for (int i = 0; i < experts.size(); i++) {
                double value = experts.get(i).recall[c];
                if (value > recallBest) {
                    best = i;
                    recallBest = value;
                }
            }
            if (best >= 0) {
                protectedExpert[best] = true;
            }
        }
        return protectedExpert;
    }

    private void cleanPool() {
        boolean[] protection = protectedExperts();
        if (pruningDoubleFaultOption.isSet() && adaptiveEnabled) {
            cleanRedundantExperts(protection);
        } else {
            cleanWeakExperts(protection);
        }
        while (poolSize() < minimumExperts || (minimumHats > 0 && count(Kind.HAT) < minimumHats)
                || (randomSubspacePoolOption.isSet() && count(Kind.RANDOM_SUBSPACE_HT) < RANDOM_SUBSPACE_TREES)
                || needsReplaySpecialist(null) || missingNbKnn()) {
            Expert expert = replacement(null);
            warmStart(expert, balancedHistory());
            experts.add(expert);
            addedExperts++;
        }
    }

    private int poolSize() {
        return experts.size() + (pairwise == null ? 0 : pairwise.size());
    }

    private void recruitPairwise() {
        if (pairwise.size() >= PairwiseSpecialists.CAPACITY || experts.size() <= 8) {
            return;
        }
        PairwiseSpecialists.Pair pair = pairwise.propose();
        if (pair == null) {
            return;
        }
        boolean[] protectedExperts = protectedExperts();
        Expert weakest = null;
        for (int i = 0; i < experts.size(); i++) {
            Expert expert = experts.get(i);
            if (!protectedExperts[i] && (weakest == null || expert.meanRecall() < weakest.meanRecall())) {
                weakest = expert;
            }
        }
        if (weakest == null) {
            return;
        }
        var specialist = pairwise.add(pair, getModelContext(), randomSeed, nextExpertId++);
        for (Sample sample : balancedHistory()) {
            specialist.train(sample.features(), sample.label(), 1);
        }
        experts.remove(weakest);
        pairwiseStarted++;
    }

    private void cleanWeakExperts(boolean[] protection) {
        Iterator<Expert> iterator = experts.iterator();
        int i = 0;
        while (iterator.hasNext()) {
            Expert expert = iterator.next();
            if (!protection[i] && expert.meanWeight() < THETA) {
                iterator.remove();
                removedExperts++;
                weakTreesPruned += expert.kind == Kind.RANDOM_SUBSPACE_HT ? 1 : 0;
            }
            i++;
        }
    }

    private void cleanRedundantExperts(boolean[] protection) {
        int size = experts.size();
        boolean[] weak = new boolean[size];
        for (int i = 0; i < size; i++) {
            weak[i] = !protection[i] && experts.get(i).meanWeight() < THETA;
        }
        boolean[] selected = new boolean[size];
        for (int i = 0; i < size; i++) {
            if (weak[i]) {
                Expert drop = redundantReplacement(experts.get(i), protection, weak, selected);
                selected[experts.indexOf(drop)] = true;
            }
        }
        for (int i = size - 1; i >= 0; i--) {
            if (selected[i]) {
                Expert removed = experts.remove(i);
                removedExperts++;
                weakTreesPruned += removed.kind == Kind.RANDOM_SUBSPACE_HT ? 1 : 0;
            }
        }
    }

    private Expert redundantReplacement(Expert original, boolean[] protection,
            boolean[] weak, boolean[] selected) {
        double recall = original.meanRecall();
        if (!Double.isFinite(recall)) {
            return original;
        }
        Expert redundant = original;
        Expert[] leaders = null;
        double strongestEvidence = 0.0;
        for (int i = 0; i < experts.size(); i++) {
            Expert candidate = experts.get(i);
            if (candidate == original || protection[i]
                    || (weak != null && (weak[i] || selected[i] || candidate.meanWeight() > 2 * THETA))
                    || Math.abs(candidate.meanRecall() - recall) > ReplayDoubleFault.RECALL_TOLERANCE) {
                continue;
            }
            if (leaders == null) {
                leaders = classLeaders();
            }
            double evidence = redundancyDifference(candidate, original, leaders);
            if (evidence > strongestEvidence + 1e-12) {
                redundant = candidate;
                strongestEvidence = evidence;
            }
        }
        if (redundant != original) {
            doubleFaultRemovalChanges++;
        }
        return redundant;
    }

    private Expert[] classLeaders() {
        Expert[] leaders = new Expert[classes];
        for (int c = 0; c < classes; c++) {
            double best = Double.NEGATIVE_INFINITY;
            for (Expert expert : experts) {
                if (expert.recallForRank(c) > best) {
                    leaders[c] = expert;
                    best = expert.recallForRank(c);
                }
            }
        }
        return leaders;
    }

    private static double redundancyDifference(Expert a, Expert b, Expert[] leaders) {
        double sum = 0;
        int count = 0;
        for (int c = 0; c < leaders.length; c++) {
            Expert reference = leaders[c];
            if (reference == null || reference == a || reference == b
                    || a.doubleFault[c] == null || b.doubleFault[c] == null) {
                continue;
            }
            double left = a.doubleFault[c].rateWith(reference.doubleFault[c]);
            double right = b.doubleFault[c].rateWith(reference.doubleFault[c]);
            if (Double.isFinite(left) && Double.isFinite(right)) {
                sum += left - right;
                count++;
            }
        }
        return count == 0 ? 0.0 : sum / count;
    }

    private void warmStart(Expert expert, List<Sample> samples) {
        for (Sample sample : samples) {
            Sample unweighted = new Sample(sample.features(), sample.label(), 1);
            expert.train(unweighted, expert.needsOriginalInstance() ? asInstance(unweighted) : null);
        }
    }

    private List<Sample> balancedHistory() {
        List<List<Sample>> groups = new ArrayList<>(classes);
        for (int c = 0; c < classes; c++) {
            groups.add(new ArrayList<>());
        }
        for (int i = 0; i < history.size() - 1; i++) {
            Sample sample = history.get(i);
            groups.get(sample.label()).add(sample);
        }
        int limit = WARM_START_PER_CLASS;
        for (List<Sample> group : groups) {
            if (!group.isEmpty()) {
                limit = Math.min(limit, group.size());
            }
        }
        List<Sample> selected = new ArrayList<>();
        for (List<Sample> group : groups) {
            sampleWithoutReplacement(group, Math.min(limit, group.size()), selected);
        }
        Collections.shuffle(selected, rng);
        return selected;
    }

    private List<Sample> classWarmStart(int target) {
        return classWarmStart(target, rng);
    }

    private List<Sample> classWarmStart(int target, Random random) {
        Ring<Sample> targets = byClass[target];
        List<Sample> positives = targets.snapshot(targets.size() - 1);
        List<Sample> others = new ArrayList<>();
        for (int c = 0; c < classes; c++) {
            if (c != target) {
                Ring<Sample> buffer = byClass[c];
                for (int i = 0; i < buffer.size(); i++) {
                    others.add(buffer.get(i));
                }
            }
        }
        int n = Math.min(WARM_START_PER_CLASS, positives.size());
        List<Sample> selected = new ArrayList<>(2 * n);
        sampleWithoutReplacement(positives, n, selected, random);
        sampleWithoutReplacement(others, Math.min(n, others.size()), selected, random);
        Collections.shuffle(selected, random);
        return selected;
    }

    private void sampleWithoutReplacement(List<Sample> source, int n, List<Sample> destination) {
        sampleWithoutReplacement(source, n, destination, rng);
    }

    private static void sampleWithoutReplacement(List<Sample> source, int n, List<Sample> destination, Random random) {
        for (int i = 0; i < n; i++) {
            Collections.swap(source, i, i + random.nextInt(source.size() - i));
            destination.add(source.get(i));
        }
    }

    private void updateFeatureMoments(double[] x) {
        for (int i = 0; i < inputs; i++) {
            double delta = x[i] - mean[i];
            mean[i] += delta / (seen + 1);
            m2[i] += delta * (x[i] - mean[i]);
        }
    }

    private double poissonRate(int label) {
        for (int c = 0; c < classes; c++) {
            poissonClassFrequency[c] = POISSON_CLASS_DECAY * poissonClassFrequency[c]
                    + (c == label ? 1.0 - POISSON_CLASS_DECAY : 0.0);
        }
        double ratio = poissonClassFrequency[argmax(poissonClassFrequency)] / poissonClassFrequency[label];
        return POISSON_BASE_RATE * (1.0 + Math.log(ratio));
    }

    private void trainPoisson(Expert expert, Sample sample, Instance instance, double rate) {
        int multiplicity = MiscUtils.poisson(rate, poissonRandom);
        poissonDraws++;
        poissonWeight += multiplicity;
        if (multiplicity == 0) {
            return;
        }
        double weight = sample.weight() * multiplicity;
        Instance weighted = instance;
        if (expert.needsOriginalInstance() && multiplicity != 1) {
            weighted = instance.copy();
            weighted.setWeight(weight);
        }
        expert.train(new Sample(sample.features(), sample.label(), weight), weighted);
    }

    private void replayDecliningMinority(int majority, int currentLabel) {
        int target = -1;
        int largestDrop = TARGET_RECALL_DROP - 1;
        for (int c = 0; c < classes; c++) {
            Ring<Boolean> outcomes = targetedRecall[c];
            if (c == majority || counts[c] == 0 || byClass[c].size() < MIN_REPLAY_SUPPORT
                    || outcomes.size() < 2 * TARGET_RECALL_WINDOW) {
                continue;
            }
            int drop = 0;
            for (int i = 0; i < TARGET_RECALL_WINDOW; i++) {
                drop += (outcomes.get(i) ? 1 : 0) - (outcomes.get(i + TARGET_RECALL_WINDOW) ? 1 : 0);
            }
            if (drop > largestDrop) {
                largestDrop = drop;
                target = c;
            }
        }
        if (target < 0) {
            return;
        }
        Ring<Sample> samples = byClass[target];
        int end = samples.size() - (target == currentLabel ? 1 : 0);
        int available = Math.min(end, TARGET_REPLAY_HISTORY);
        Sample prior = samples.get(end - available + targetedReplayRandom.nextInt(available));
        Sample replaySample = new Sample(prior.features(), target, 1.0);
        replayTo(replaySample, rankReplayExperts(target, TARGET_REPLAY_RECIPIENTS), TARGET_REPLAY_RECIPIENTS);
    }

    private void replayTo(Sample sample, List<Expert> recipients, int quota) {
        Instance instance = null;
        for (int i = 0; i < quota; i++) {
            Expert expert = recipients.get(i);
            if (expert.needsOriginalInstance() && instance == null) {
                instance = asInstance(sample);
            }
            expert.train(sample, instance);
        }
        replayDraws++;
        replayUpdates += quota;
    }

    private Sample augment(Sample source, double ratio, double majorityRecall, double weight) {
        double sigma = ratio < 2 ? 0 : 0.01 * Math.min(3, 1 + 0.25 * (ratio - 2));
        if (majorityRecall < criticalRecall(ratio)) {
            sigma *= 0.3;
        }
        if (postDrift > 0) {
            sigma *= 0.5;
        }
        if (sigma == 0 || seen < 1) {
            return new Sample(source.features(), source.label(), weight);
        }
        if (std == null || seen - stdStep >= 500) {
            std = new double[inputs];
            for (int i = 0; i < inputs; i++) {
                std[i] = Math.max(1e-8, Math.sqrt(Math.max(0, m2[i] / seen)));
            }
            stdStep = seen;
        }
        double[] features = source.features().clone();
        for (int i = 0; i < inputs; i++) {
            features[i] += sigma * std[i] * rng.nextGaussian();
        }
        return new Sample(features, source.label(), weight);
    }

    private Instance asInstance(Sample sample) {
        double[] values = new double[inputs + 1];
        int classIndex = getModelContext().classIndex();
        System.arraycopy(sample.features(), 0, values, 0, classIndex);
        values[classIndex] = sample.label();
        System.arraycopy(sample.features(), classIndex, values, classIndex + 1, inputs - classIndex);
        Instance instance = new DenseInstance(sample.weight(), values);
        instance.setDataset(getModelContext());
        return instance;
    }

    private void replay(int majority, double ratio, double weight) {
        double majorityRecall = majorityRecall(majority);
        int k = Math.min(REPLAY_K, Math.getExponent(ratio));
        if (ratio < 3) {
            k = Math.max(0, Math.max(1, k) - 1);
        } else if (ratio > 15) {
            k++;
        }
        if (majorityRecall < interpolate(ratio, 0.40, 0.15)) {
            k = 0;
        } else if (majorityRecall < criticalRecall(ratio)) {
            k /= 2;
        }
        if (k == 0) {
            return;
        }
        int[] eligible = new int[classes];
        int size = 0;
        for (int c = 0; c < classes; c++) {
            if (c != majority && counts[c] > 0 && byClass[c].size() > 0
                    && byClass[c].size() + usableFallback(c) >= MIN_REPLAY_SUPPORT) {
                eligible[size++] = c;
            }
        }
        if (size == 0) {
            return;
        }

        int quota = (2 * experts.size() + 2) / 3;
        List<List<Expert>> rankings = new ArrayList<>(Collections.nCopies(classes, null));
        ErrorPair pair = null;
        int pairClass = -1;
        boolean tryPair = replayErrors != null && adaptiveEnabled && k >= 2
                && ++pairedReplayCadence % 5 == 0;
        for (int draw = 0; draw < k; draw++) {
            int label = adaptive.choose(eligible, size, rng);
            Ring<Sample> samples = byClass[label];
            int index = rng.nextInt(samples.size() + usableFallback(label));
            boolean fromFallback = index >= samples.size();
            Sample source = fromFallback
                    ? fallback[label].get(index - samples.size()) : samples.get(index);
            if (draw == 0 && tryPair) {
                pair = takeErrorPair(label);
                if (pair != null) {
                    pairClass = label;
                    pairedReplayEvents++;
                }
            }
            if (pair != null && draw < 2) {
                source = draw == 0 ? pair.missedMinority() : pair.falseAlarm();
                label = pairClass;
                fromFallback = false;
                index = -1;  // A paired draw comes from the error buffer.
            }
            Sample augmented = augment(source, ratio, majorityRecall, weight);
            List<Expert> recipients = rankings.get(label);
            if (recipients == null) {
                recipients = rankReplayExperts(label, quota);
                rankings.set(label, recipients);
            }
            replayTo(augmented, recipients, quota);
            if (fromFallback) {
                fallbackDraws++;
            }
            if (replayTrace != null) {
                long[] ids = new long[quota];
                for (int i = 0; i < quota; i++) {
                    ids[i] = recipients.get(i).id;
                }
                replayTrace.accept(new ReplayDraw(label, index, fromFallback, ids));
            }
        }
    }

    private ErrorPair takeErrorPair(int minority) {
        int confused = -1;
        long freshestPair = Long.MIN_VALUE;
        for (int c = 0; c < classes; c++) {
            ReplayError missed = replayErrors[minority][c];
            ReplayError falseAlarm = replayErrors[c][minority];
            if (missed == null || falseAlarm == null) {
                continue;
            }
            long oldest = Math.min(missed.step(), falseAlarm.step());
            if (seen - oldest <= PERIOD && oldest > freshestPair) {
                confused = c;
                freshestPair = oldest;
            }
        }
        if (confused < 0) {
            return null;
        }
        ErrorPair pair = new ErrorPair(replayErrors[minority][confused].sample(),
                replayErrors[confused][minority].sample());
        replayErrors[minority][confused] = null;
        replayErrors[confused][minority] = null;
        return pair;
    }

    private List<Expert> rankReplayExperts(int label, int quota) {
        List<Expert> recipients = new ArrayList<>(experts);
        recipients.removeIf(e -> e.kind.isAnchor());
        recipients.sort(Comparator.comparingDouble((Expert e) -> e.recallForRank(label))
                .thenComparingDouble(e -> e.logWeight[label])
                .reversed().thenComparingLong(e -> e.id));
        if (replayDoubleFaultOption.isSet() && adaptiveEnabled && quota < recipients.size()) {
            diversifyRecipients(recipients, label, quota);
        }
        return recipients;
    }

    private void observeDoubleFault(int label, Votes votes) {
        int position = doubleFaultPosition[label];
        for (int i = 0; i < votes.experts().length; i++) {
            Expert expert = votes.experts()[i];
            if (expert.doubleFault == null) {
                continue;
            }
            ReplayDoubleFault history = expert.doubleFault[label];
            if (history == null) {
                history = new ReplayDoubleFault();
                expert.doubleFault[label] = history;
            }
            history.observe(position, votes.predictions()[i], label);
        }
        doubleFaultPosition[label] = (position + 1) % ReplayDoubleFault.CAPACITY;
    }

    private void diversifyRecipients(List<Expert> ranked, int label, int quota) {
        boolean changed = false;
        // Keep the original recall leader. Within the tolerance, keep the
        // baseline order on equal double fault or insufficient joint history.
        for (int slot = 1; slot < quota; slot++) {
            Expert recallLeader = ranked.get(slot);
            double minimumRecall = recallLeader.recallForRank(label) - ReplayDoubleFault.RECALL_TOLERANCE;
            double best = sharedErrors(ranked, recallLeader, label, slot);
            if (!Double.isFinite(best)) {
                continue;
            }
            int winner = slot;
            for (int i = slot + 1; i < ranked.size(); i++) {
                Expert candidate = ranked.get(i);
                if (candidate.recallForRank(label) >= minimumRecall) {
                    double errors = sharedErrors(ranked, candidate, label, slot);
                    if (errors < best - 1e-12) {
                        winner = i;
                        best = errors;
                    }
                }
            }
            if (winner != slot) {
                ranked.add(slot, ranked.remove(winner));
                changed |= winner >= quota;
            }
        }
        if (changed) {
            doubleFaultRankingChanges++;
        }
    }

    private static double sharedErrors(List<Expert> ranked, Expert candidate, int label, int selected) {
        ReplayDoubleFault history = candidate.doubleFault[label];
        if (history == null) {
            return Double.NaN;
        }
        double sum = 0;
        for (int i = 0; i < selected; i++) {
            sum += history.rateWith(ranked.get(i).doubleFault[label]);
        }
        return sum / selected;
    }

    private int usableFallback(int label) {
        return byClass[label].size() >= MIN_REPLAY_SUPPORT || fallback[label] == null
                ? 0 : fallback[label].size();
    }

    private int count(Kind kind) {
        int count = 0;
        for (Expert expert : experts) {
            if (expert.kind == kind) {
                count++;
            }
        }
        return count;
    }

    private static int argmax(double[] values) {
        int best = 0;
        for (int i = 1; i < values.length; i++) {
            if (values[i] > values[best]) {
                best = i;
            }
        }
        return best;
    }

    private static int argmax(int[] values) {
        int best = 0;
        for (int i = 1; i < values.length; i++) {
            if (values[i] > values[best]) {
                best = i;
            }
        }
        return best;
    }

    /** Zero-based input positions, including the pretraining prefix. */
    public long[] driftPoints() {
        return driftPoints.stream().mapToLong(Long::longValue).toArray();
    }

    @Override
    public Measurement[] getModelMeasurementsImpl() {
        return new Measurement[] {
            new Measurement("experts", poolSize()),
            new Measurement("maximum active stable and boost experts", maximumActiveExperts),
            new Measurement("local tree warnings", treeWarnings),
            new Measurement("local tree drifts", treeDrifts),
            new Measurement("local tree candidates", treeCandidates),
            new Measurement("local tree promotions", treePromotions),
            new Measurement("weak subspace trees pruned", weakTreesPruned),
            new Measurement("ROSE voting enabled", roseVotingOption.isSet() ? 1 : 0),
            new Measurement("boost fits", boostBranch == null ? 0 : boostBranch.fitted()),
            new Measurement("boost post-drift triggers", boostBranch == null ? 0 : boostBranch.postDriftEvents()),
            new Measurement("boost post-drift fits", boostBranch == null ? 0 : boostBranch.postDriftFits()),
            new Measurement("boost SGBT updates", boostBranch == null ? 0 : boostBranch.sgbtUpdates()),
            new Measurement("boost SGBT selections", boostBranch == null ? 0 : boostBranch.sgbtSelections()),
            new Measurement("boost SGBT voting rows", boostBranch == null ? 0 : boostBranch.sgbtVotingRows()),
            new Measurement("boost promotions", boostBranch == null ? 0 : boostBranch.promoted()),
            new Measurement("boost retirements", boostBranch == null ? 0 : boostBranch.retired()),
            new Measurement("boost training mode", boostBranch == null ? 0 : boostBranch.mode().ordinal()),
            new Measurement("boost active experts", boostBranch == null ? 0 : boostBranch.activeCount()),
            new Measurement("boost maximum active", boostBranch == null ? 0 : boostBranch.maxActive()),
            new Measurement("boost changed decisions", boostBranch == null ? 0 : boostBranch.changes()),
            new Measurement("HAT experts", count(Kind.HAT)),
            new Measurement("RandomSubspaceHT experts", count(Kind.RANDOM_SUBSPACE_HT)),
            new Measurement("minimum observed RandomSubspaceHT experts", minimumObservedSubspaceTrees),
            new Measurement("projected HAT experts", experts.stream().filter(e -> e.subspace != null).count()),
            new Measurement("pairwise HAT experts", pairwise == null ? 0 : pairwise.size()),
            new Measurement("pairwise started", pairwiseStarted),
            new Measurement("pairwise retired", pairwiseRetired),
            new Measurement("pairwise training updates", pairwise == null ? 0 : pairwise.trainingUpdates()),
            new Measurement("pairwise decisions changed", pairwise == null ? 0 : pairwise.decisionsChanged()),
            new Measurement("LDA experts", count(Kind.LDA)),
            new Measurement("perceptron experts", count(Kind.PERCEPTRON)),
            new Measurement("logistic SGD experts", count(Kind.LOGISTIC_SGD)),
            new Measurement("Naive Bayes experts", count(Kind.NAIVE_BAYES)),
            new Measurement("kNN experts", count(Kind.NEAREST_NEIGHBORS)),
            new Measurement("stream updates", seen),
            new Measurement("LDA stream updates", ldaUpdates),
            new Measurement("logistic SGD stream updates", logisticUpdates),
            new Measurement("prediction cache hits", cacheHits),
            new Measurement("drift alarms", driftAlarms),
            new Measurement("minority F1 recoveries", minorityF1Recoveries),
            new Measurement("calibrated vote changes", voteCalibration == null ? 0 : voteCalibration.changes()),
            new Measurement("active calibration refreshes", voteCalibration == null ? 0 : voteCalibration.activeRefreshes()),
            new Measurement("stacked vote changes", stackedVote == null ? 0 : stackedVote.changes()),
            new Measurement("active stacked vote refreshes", stackedVote == null ? 0 : stackedVote.activeRefreshes()),
            new Measurement("experts added", addedExperts),
            new Measurement("experts removed", removedExperts),
            new Measurement("replay draws", replayDraws),
            new Measurement("Poisson draws", poissonDraws),
            new Measurement("Poisson weight", poissonWeight),
            new Measurement("replay recipient updates", replayUpdates),
            new Measurement("rare fallback draws", fallbackDraws),
            new Measurement("double fault recipient set changes", doubleFaultRankingChanges),
            new Measurement("double fault removal changes", doubleFaultRemovalChanges),
            new Measurement("minimum observed experts", minimumObservedExperts),
            new Measurement("maximum observed experts", maximumObservedExperts),
            new Measurement("minimum observed HATs with floor enabled", minimumHats > 0 ? minimumObservedHats : 0),
            new Measurement("DDCW Q window updates", qWindowUpdates),
            new Measurement("minority margin overrides", minorityMarginGuard == null ? 0 : minorityMarginGuard.overrides()),
            new Measurement("minority margin active refreshes", minorityMarginGuard == null ? 0 : minorityMarginGuard.nonzeroRefreshes()),
            new Measurement("paired replay events", pairedReplayEvents),
            new Measurement("background candidates started", backgroundStarted),
            new Measurement("background candidates promoted", backgroundPromoted),
            new Measurement("background promotion events", backgroundPromotionEvents),
            new Measurement("background joint promotions", backgroundJointPromotions),
        };
    }

    @Override
    public void getModelDescription(StringBuilder out, int indent) {
        out.append(forestPool ? (pairwise == null ? "CAPS with multiclass HATs" : "CAPS with multiclass and pairwise HATs")
                : randomSubspacePoolOption.isSet() ? "CAPS with ten RandomSubspaceHT and Gaussian Naive Bayes experts"
                : nbOnlyCompanionsOption.isSet() ? "CAPS with projected HAT and Gaussian Naive Bayes experts"
                : nbKnnExpertsOption.isSet() ? "CAPS with projected HAT, diagonal LDA, Naive Bayes and kNN experts"
                : alternativeExpertsOption.isSet()
                ? "CAPS with projected HAT, logistic SGD, Naive Bayes and kNN experts"
                : "CAPS with HAT, diagonal LDA and perceptron experts");
        if (singleExpertReplacement != null) {
            out.append(" with single expert replacement: ").append(singleExpertReplacementOption.getChosenLabel());
        }
    }

    private record BackgroundTrial(ArrayList<Expert> displaced, ArrayList<Expert> candidates,
            BackgroundExpertEvaluation[] evaluations)
            implements Serializable {}

    private final class Expert implements Serializable {
        private static final long serialVersionUID = 1L;
        final Kind kind;
        long id;
        final double[] recall = new double[classes];
        final double[] logWeight = new double[classes];
        final ReplayDoubleFault[] doubleFault;
        final QDiversityHistory qHistory;
        final BudgetedHAT tree;
        final TreeSubspace subspace;
        final LinearExperts.Lda lda;
        final LinearExperts.Perceptron perceptron;
        final AbstractClassifier moaLearner;
        final double[] voteTruePositives;
        final double[] voteActualSupport;
        final double[] votePredictedSupport;
        final RoseVoteQuality roseQuality;
        final ADWIN warning;
        final ADWIN drift;
        long nextTreeTrial;
        long age;

        Expert(Kind kind) {
            this(kind, nextExpertId++);
        }

        Expert(Kind kind, long id) {
            this.kind = kind;
            this.id = id;
            boolean trackDrift = localTreeRenewalOption.isSet() && kind == Kind.RANDOM_SUBSPACE_HT;
            roseQuality = roseVotingOption.isSet() ? new RoseVoteQuality(classes) : null;
            warning = trackDrift ? new ADWIN(1e-3) : null;
            drift = trackDrift ? new ADWIN(1e-5) : null;
            boolean f1Voting = minorityF1VotingOption.isSet();
            voteTruePositives = f1Voting ? new double[classes] : null;
            voteActualSupport = f1Voting ? new double[classes] : null;
            votePredictedSupport = f1Voting ? new double[classes] : null;
            qHistory = ddcwDiversityOption.isSet() ? new QDiversityHistory() : null;
            doubleFault = doubleFaultPosition != null && (!kind.isAnchor() || pruningDoubleFaultOption.isSet())
                    ? new ReplayDoubleFault[classes] : null;
            Arrays.fill(recall, Double.NaN);
            lda = kind == Kind.LDA ? new LinearExperts.Lda(classes, inputs) : null;
            perceptron = kind == Kind.PERCEPTRON ? new LinearExperts.Perceptron(classes, inputs) : null;
            moaLearner = switch (kind) {
                case LOGISTIC_SGD -> {
                    var logistic = new SGDMultiClass();
                    logistic.lossFunctionOption.setChosenLabel("LOGLOSS");
                    logistic.learningRateOption.setValue(0.01);
                    yield logistic;
                }
                case NAIVE_BAYES -> new NaiveBayes();
                case RANDOM_SUBSPACE_HT -> newSubspaceTree(inputs, randomSeed + (int) id);
                case NEAREST_NEIGHBORS -> {
                    var neighbors = new kNN();
                    neighbors.kOption.setValue(9);
                    neighbors.limitOption.setValue(128);
                    yield neighbors;
                }
                default -> null;
            };
            if (moaLearner != null) {
                moaLearner.prepareForUse();
                moaLearner.setModelContext(getModelContext());
            }
            if (kind == Kind.HAT) {
                subspace = treeHeavySubspacesOption.isSet() && (!forestPool || id >= 2) ? new TreeSubspace(getModelContext(),
                        new Random(randomSeed + id * 0x9E3779B97F4A7C15L)) : null;
                tree = new BudgetedHAT();
                tree.maxByteSizeOption.setValue(HAT_BYTES);
                tree.memoryEstimatePeriodOption.setValue(HAT_ESTIMATE_PERIOD);
                tree.gracePeriodOption.setValue(20 + rng.nextInt(180));
                tree.setRandomSeed(randomSeed);
                tree.setModelContext(subspace == null ? getModelContext() : subspace.header);
                tree.prepareForUse();
            } else {
                tree = null;
                subspace = null;
            }
        }

        boolean needsOriginalInstance() {
            return moaLearner != null || (tree != null && subspace == null);
        }

        void train(Sample sample, Instance instance) {
            switch (kind) {
                case HAT -> tree.trainOnInstance(subspace == null ? instance
                        : subspace.project(sample.features(), sample.label(), sample.weight()));
                case LDA -> lda.train(sample.features(), sample.label(), sample.weight());
                case PERCEPTRON -> perceptron.train(sample.features(), sample.label(), sample.weight());
                case LOGISTIC_SGD, NAIVE_BAYES, NEAREST_NEIGHBORS, RANDOM_SUBSPACE_HT -> moaLearner.trainOnInstance(instance);
            }
        }

        double[] votes(double[] x, Instance instance) {
            return switch (kind) {
                case HAT -> tree.getVotesForInstance(subspace == null ? instance
                        : subspace.project(x, Double.NaN, instance.weight()));
                case LDA -> lda.votes(x);
                case PERCEPTRON -> perceptron.votes(x);
                case LOGISTIC_SGD, NAIVE_BAYES, NEAREST_NEIGHBORS, RANDOM_SUBSPACE_HT -> moaLearner.getVotesForInstance(instance);
            };
        }

        double voteWeight(int label, int majority) {
            double weight = Math.exp(logWeight[label]);
            if (majority >= 0 && label != majority && counts[label] > 0) {
                double f1 = (2 * voteTruePositives[label] + VOTE_F1_PRIOR)
                        / (voteActualSupport[label] + votePredictedSupport[label] + 2 * VOTE_F1_PRIOR);
                return weight * (0.5 + f1);
            }
            return weight;
        }

        void observeVote(int label, int prediction) {
            for (int c = 0; c < classes; c++) {
                voteTruePositives[c] *= VOTE_F1_DECAY;
                voteActualSupport[c] *= VOTE_F1_DECAY;
                votePredictedSupport[c] *= VOTE_F1_DECAY;
            }
            voteActualSupport[label]++;
            if (prediction >= 0) {
                votePredictedSupport[prediction]++;
                if (prediction == label) {
                    voteTruePositives[label]++;
                }
            }
        }

        double recallForRank(int label) {
            return Double.isNaN(recall[label]) ? Double.NEGATIVE_INFINITY : recall[label];
        }

        double meanRecall() {
            double sum = 0;
            int n = 0;
            for (double value : recall) {
                if (!Double.isNaN(value)) {
                    sum += value;
                    n++;
                }
            }
            return n == 0 ? Double.NEGATIVE_INFINITY : sum / n;
        }

        double meanWeight() {
            double sum = 0;
            for (double value : logWeight) {
                sum += Math.exp(value);
            }
            return sum / classes;
        }
    }

    static final class TreeSubspace implements Serializable {
        private static final long serialVersionUID = 1L;
        private final int[] features;
        private final InstancesHeader header;

        TreeSubspace(InstancesHeader source, Random random) {
            this(source, random, source.classAttribute());
        }

        TreeSubspace(InstancesHeader source, Random random, Attribute target) {
            int inputs = source.numAttributes() - 1;
            int half = inputs / 2;
            int size = inputs == 0 ? 0 : half + 1 + random.nextInt(inputs - half);
            int[] available = new int[inputs];
            for (int i = 0; i < inputs; i++) {
                available[i] = i;
            }
            for (int i = 0; i < size; i++) {
                int chosen = i + random.nextInt(inputs - i);
                int feature = available[chosen];
                available[chosen] = available[i];
                available[i] = feature;
            }
            features = Arrays.copyOf(available, size);
            Arrays.sort(features);
            var attributes = new ArrayList<Attribute>(size + 1);
            for (int feature : features) {
                int index = feature < source.classIndex() ? feature : feature + 1;
                attributes.add(source.attribute(index));
            }
            attributes.add(target);
            var projected = new Instances(source.getRelationName(), attributes, 0);
            projected.setClassIndex(size);
            header = new InstancesHeader(projected);
        }

        InstancesHeader header() { return header; }

        Instance project(double[] x, double label, double weight) {
            double[] values = new double[features.length + 1];
            for (int i = 0; i < features.length; i++) {
                values[i] = x[features[i]];
            }
            values[features.length] = label;
            Instance projected = new DenseInstance(weight, values);
            projected.setDataset(header);
            return projected;
        }
    }

    static final class BudgetedHAT extends HoeffdingAdaptiveTree {
        private static final long serialVersionUID = 1L;
        private long updates;
        private boolean frozen;

        @Override
        public void resetLearningImpl() {
            super.resetLearningImpl();
            updates = 0;
            frozen = false;
        }

        @Override
        public void trainOnInstanceImpl(Instance instance) {
            if (frozen) {
                return;
            }
            super.trainOnInstanceImpl(instance);
            updates++;
            if (updates % memoryEstimatePeriodOption.getValue() == 0) {
                long bytes = SizeOf.fullSizeOf(treeRoot);
                if (bytes <= 0) {
                    throw new IllegalStateException("MOA HAT memory checks require the SizeOf Java agent.");
                }
                frozen = bytes >= maxByteSizeOption.getValue();
            }
        }

        boolean isFrozen() {
            return frozen;
        }
    }

    static final class PageHinkley implements Serializable {
        private static final long serialVersionUID = 1L;
        private long time;
        private long sinceAlarm = 2000;
        private double mean;
        private double cumulative;
        private double minimum;

        boolean update(boolean correct) {
            double error = correct ? 0 : 1;
            sinceAlarm++;
            mean += (error - mean) / ++time;
            cumulative += error - mean - 0.005;
            minimum = Math.min(minimum, cumulative);
            if (sinceAlarm >= 2000 && cumulative - minimum > 100) {
                time = sinceAlarm = 0;
                mean = cumulative = minimum = 0;
                return true;
            }
            return false;
        }
    }
}
