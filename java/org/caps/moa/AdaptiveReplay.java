package org.caps.moa;

import java.io.Serializable;
import java.util.Arrays;
import java.util.Random;

/** Reallocates the existing replay budget using predictions from earlier samples. */
final class AdaptiveReplay implements Serializable {
    private static final long serialVersionUID = 1L;
    private final Ring<Integer>[] recall;
    private final Ring<Integer>[] precision;
    private final double[] weights;
    private final Random rng;
    private boolean enabled = true;

    @SuppressWarnings("unchecked")
    AdaptiveReplay(int classes, int seed) {
        recall = (Ring<Integer>[]) new Ring<?>[classes];
        precision = (Ring<Integer>[]) new Ring<?>[classes];
        weights = new double[classes];
        rng = new Random(seed);
        clear();
    }

    void clear() {
        Arrays.fill(weights, 1.0);
        for (int c = 0; c < weights.length; c++) {
            recall[c] = new Ring<>(75);
            precision[c] = new Ring<>(50);
        }
    }

    void setEnabled(boolean enabled) {
        this.enabled = enabled;
        clear();
    }

    int choose(int[] labels, int count, Random uniformRng) {
        int uniform = labels[uniformRng.nextInt(count)];
        if (!enabled || count == 1) {
            return uniform;
        }
        double min = Double.POSITIVE_INFINITY;
        double max = 0;
        double sum = 0;
        for (int i = 0; i < count; i++) {
            double weight = weights[labels[i]];
            min = Math.min(min, weight);
            max = Math.max(max, weight);
            sum += weight;
        }
        if (max - min <= 1e-12 || rng.nextDouble() < 0.5) {
            return uniform;
        }
        double draw = rng.nextDouble() * sum;
        for (int i = 0; i < count - 1; i++) {
            draw -= weights[labels[i]];
            if (draw < 0) {
                return labels[i];
            }
        }
        return labels[count - 1];
    }

    void observe(int label, int prediction) {
        if (!enabled) {
            return;
        }
        int correct = label == prediction ? 1 : 0;
        recall[label].add(correct);
        precision[prediction].add(correct);
        updateWeight(label);
        if (label != prediction) {
            updateWeight(prediction);
        }
    }

    private void updateWeight(int label) {
        Ring<Integer> outcomes = recall[label];
        Ring<Integer> predicted = precision[label];
        if (outcomes.size() < 75 || predicted.size() < 20) {
            return;
        }
        double reference = sum(outcomes, 0, 50) / 50.0;
        double recent = sum(outcomes, 50, 75) / 25.0;
        double precisionFactor = 2.0 * sum(predicted, 0, predicted.size()) / predicted.size();
        weights[label] = (1 + 4 * Math.max(0, reference - recent))
                * Math.min(1, Math.max(0.25, precisionFactor));
    }

    private static int sum(Ring<Integer> history, int start, int end) {
        int result = 0;
        for (int i = start; i < end; i++) {
            result += history.get(i);
        }
        return result;
    }
}
