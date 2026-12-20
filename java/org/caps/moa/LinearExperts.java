package org.caps.moa;

import java.io.Serializable;

final class LinearExperts {
    private LinearExperts() {}

    static final class Lda implements Serializable {
        private static final long serialVersionUID = 1L;
        private final double[] counts;
        private final double[][] means;
        private final double[] m2;
        private double total;
        private int observed;

        Lda(int classes, int features) {
            counts = new double[classes];
            means = new double[classes][features];
            m2 = new double[features];
        }

        void train(double[] x, int label, double weight) {
            if (counts[label] == 0) {
                observed++;
            }
            counts[label] += weight;
            total += weight;
            double[] mean = means[label];
            for (int i = 0; i < x.length; i++) {
                double delta = x[i] - mean[i];
                mean[i] += weight / counts[label] * delta;
                m2[i] += weight * delta * (x[i] - mean[i]);
            }
        }

        double[] votes(double[] x) {
            if (observed == 0) {
                return null;
            }
            double[] logits = new double[counts.length];
            double max = Double.NEGATIVE_INFINITY;
            double dof = Math.max(1.0, total - observed);
            for (int c = 0; c < counts.length; c++) {
                if (counts[c] == 0) {
                    logits[c] = Double.NEGATIVE_INFINITY;
                    continue;
                }
                double[] mean = means[c];
                double score = Math.log(counts[c] + 1.0);
                for (int i = 0; i < x.length; i++) {
                    double variance = Math.max(m2[i] / dof, 1e-4);
                    score += (x[i] - 0.5 * mean[i]) * (mean[i] / variance);
                }
                logits[c] = score;
                max = Math.max(max, score);
            }
            for (int c = 0; c < logits.length; c++) {
                logits[c] = Math.exp(logits[c] - max);
            }
            return logits;
        }
    }

    /** PerceptronMask uses sklearn's linear perceptron and sigmoid OvR votes. */
    static final class Perceptron implements Serializable {
        private static final long serialVersionUID = 1L;
        private final double[][] weights;
        private final double[] bias;
        private final boolean binary;
        private boolean fitted;

        Perceptron(int classes, int features) {
            binary = classes == 2;
            weights = new double[binary ? 1 : classes][features];
            bias = new double[weights.length];
        }

        void train(double[] x, int label, double weight) {
            for (int c = 0; c < weights.length; c++) {
                int target = label == (binary ? 1 : c) ? 1 : -1;
                if (target * score(c, x) <= 0.0) {
                    for (int i = 0; i < x.length; i++) {
                        weights[c][i] += target * weight * x[i];
                    }
                    bias[c] += target * weight;
                }
            }
            fitted = true;
        }

        double[] votes(double[] x) {
            if (!fitted) {
                return null;
            }
            if (binary) {
                double positive = sigmoid(score(0, x));
                return new double[] {1 - positive, positive};
            }
            double[] result = new double[weights.length];
            for (int c = 0; c < result.length; c++) {
                result[c] = sigmoid(score(c, x));
            }
            return result;
        }

        private double score(int c, double[] x) {
            double result = bias[c];
            for (int i = 0; i < x.length; i++) {
                result += weights[c][i] * x[i];
            }
            return result;
        }

        private static double sigmoid(double score) {
            return 1.0 / (1.0 + Math.exp(-score));
        }
    }
}
