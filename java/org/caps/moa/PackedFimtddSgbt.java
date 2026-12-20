package org.caps.moa;

import java.util.Arrays;
import moa.classifiers.core.AttributeSplitSuggestion;
import moa.classifiers.core.attributeclassobservers.FIMTDDNumericAttributeClassObserver;
import moa.classifiers.core.conditionaltests.NumericAttributeBinaryTest;
import moa.classifiers.core.splitcriteria.SplitCriterion;
import moa.classifiers.core.splitcriteria.VarianceReductionSplitCriterion;
import moa.classifiers.meta.StreamingGradientBoostedTrees;
import moa.classifiers.trees.FIMTDD;
import moa.options.ClassOption;

/** Storage-only replacement for the numeric observers in the pinned MOA FIMTDD. */
final class PackedFimtddSgbt extends StreamingGradientBoostedTrees {
    private static final long serialVersionUID = 1L;

    @Override
    protected Object getPreparedClassOption(ClassOption option) {
        Object prepared = super.getPreparedClassOption(option);
        if (option != baseLearnerOption) {
            return prepared;
        }
        FIMTDD original = (FIMTDD) prepared;
        var packed = new PackedTree();
        packed.getOptions().setViaCLIString(original.getOptions().getAsCLIString());
        packed.prepareForUse();
        return packed;
    }

    private static final class PackedTree extends FIMTDD {
        private static final long serialVersionUID = 1L;

        @Override
        protected FIMTDDNumericAttributeClassObserver newNumericClassObserver() {
            return new Observer();
        }
    }

    static final class Observer extends FIMTDDNumericAttributeClassObserver {
        private static final long serialVersionUID = 1L;
        // Node zero is the absent-child marker. Each cell has the same six
        // binary64 accumulators as the original pair of DoubleVectors.
        private static final int STRIDE = 7;
        private double[] values = new double[STRIDE * 5];
        private int[] children = new int[2 * 5];
        private int size;

        @Override
        public void observeAttributeClass(double value, double target, double weight) {
            if (Double.isNaN(value)) {
                return;
            }
            if (size == 0) {
                append(value, target);
                return;
            }
            int node = 1;
            while (true) {
                double cut = values[node * STRIDE];
                boolean right = value > cut;
                int statistics = node * STRIDE + (right ? 4 : 1);
                values[statistics] += 1.0;
                values[statistics + 1] += target;
                values[statistics + 2] += target * target;
                if (value == cut) {
                    return;
                }
                int link = node * 2 + (right ? 1 : 0);
                node = children[link];
                if (node == 0) {
                    int child = append(value, target);
                    children[link] = child;
                    return;
                }
            }
        }

        private int append(double value, double target) {
            int node = ++size;
            int capacity = children.length / 2;
            if (node == capacity) {
                int next = capacity + Math.max(4, capacity / 8);
                values = Arrays.copyOf(values, STRIDE * next);
                children = Arrays.copyOf(children, 2 * next);
            }
            int start = node * STRIDE;
            values[start] = value;
            values[start + 1] = 1.0;
            values[start + 2] += target;
            values[start + 3] += target * target;
            return node;
        }

        @Override
        public AttributeSplitSuggestion getBestEvaluatedSplitSuggestion(SplitCriterion criterion,
                double[] parent, int attribute, boolean binaryOnly) {
            if (size == 0) {
                return null;
            }
            var search = new Search(criterion, parent);
            traverse(1, search);
            return search.bestNode == 0 ? null : new AttributeSplitSuggestion(
                new NumericAttributeBinaryTest(attribute, values[search.bestNode * STRIDE], true),
                search.bestDistribution, search.bestMerit);
        }

        private void traverse(int node, Search search) {
            if (node == 0 || search.right[0] == 0) {
                return;
            }
            traverse(children[node * 2], search);
            int start = node * STRIDE + 1;
            for (int i = 0; i < 3; i++) {
                search.left[i] += values[start + i];
                search.right[i] -= values[start + i];
                search.parent[i] = search.left[i] + search.right[i];
            }
            double merit = search.criterion.getMeritOfSplit(search.parent, search.distribution);
            if (search.bestNode == 0 || merit > search.bestMerit) {
                search.bestNode = node;
                search.bestMerit = merit;
                System.arraycopy(search.left, 0, search.bestDistribution[0], 0, 3);
                System.arraycopy(search.right, 0, search.bestDistribution[1], 0, 3);
            }
            traverse(children[node * 2 + 1], search);
            for (int i = 0; i < 3; i++) {
                search.left[i] -= values[start + i];
                search.right[i] += values[start + i];
            }
        }

        @Override
        public void removeBadSplits(SplitCriterion criterion, double ratio, double merit, double bound) {
            // Pinned MOA's implementation only clears a local node reference;
            // it never modifies the tree or persistent statistics.
            if (criterion.getClass() != VarianceReductionSplitCriterion.class) {
                throw new IllegalStateException("Packed FIMTDD was verified with variance reduction.");
            }
        }

        private static final class Search {
            final SplitCriterion criterion;
            final double[] parent = new double[3];
            final double[] left = new double[3];
            final double[] right;
            final double[][] distribution;
            final double[][] bestDistribution = new double[2][3];
            int bestNode;
            double bestMerit;

            Search(SplitCriterion criterion, double[] parent) {
                this.criterion = criterion;
                right = parent.clone();
                distribution = new double[][]{left, right};
            }
        }
    }
}
