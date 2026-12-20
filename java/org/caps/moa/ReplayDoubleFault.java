package org.caps.moa;

import java.io.Serializable;

/** Class-specific correctness history over the last 128 observations of a class. */
final class ReplayDoubleFault implements Serializable {
    private static final long serialVersionUID = 1L;
    static final int CAPACITY = 128;
    static final int MIN_SUPPORT = 32;
    static final double RECALL_TOLERANCE = 0.02;
    private final long[] seen = new long[CAPACITY / Long.SIZE];
    private final long[] errors = new long[CAPACITY / Long.SIZE];

    void observe(int position, int prediction, int label) {
        int word = position / Long.SIZE;
        long mask = 1L << (position % Long.SIZE);
        seen[word] = prediction >= 0 ? seen[word] | mask : seen[word] & ~mask;
        errors[word] = prediction >= 0 && prediction != label
                ? errors[word] | mask : errors[word] & ~mask;
    }

    double rateWith(ReplayDoubleFault other) {
        if (other == null) {
            return Double.NaN;
        }
        int support = 0;
        int bothWrong = 0;
        for (int i = 0; i < seen.length; i++) {
            support += Long.bitCount(seen[i] & other.seen[i]);
            bothWrong += Long.bitCount(errors[i] & other.errors[i]);
        }
        return support >= MIN_SUPPORT ? (double) bothWrong / support : Double.NaN;
    }
}
