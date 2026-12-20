package org.caps.moa;

import java.io.Serializable;
import java.util.Arrays;

/** Correctness of one expert on a fixed, non-overlapping DDCW window. */
final class QDiversityHistory implements Serializable {
    private static final long serialVersionUID = 1L;
    static final int WINDOW = 1000;
    private static final int MIN_JOINT_SUPPORT = 32;
    private final long[] seen = new long[(WINDOW + Long.SIZE - 1) / Long.SIZE];
    private final long[] correct = new long[seen.length];

    void observe(int position, int prediction, int label) {
        if (prediction >= 0) {
            int word = position / Long.SIZE;
            long mask = 1L << (position % Long.SIZE);
            seen[word] |= mask;
            if (prediction == label) {
                correct[word] |= mask;
            }
        }
    }

    double qWith(QDiversityHistory other) {
        int n00 = 0, n01 = 0, n10 = 0, n11 = 0;
        for (int i = 0; i < seen.length; i++) {
            long bothSeen = seen[i] & other.seen[i];
            long left = correct[i] & bothSeen;
            long right = other.correct[i] & bothSeen;
            n00 += Long.bitCount(bothSeen & ~(left | right));
            n01 += Long.bitCount(right & ~left);
            n10 += Long.bitCount(left & ~right);
            n11 += Long.bitCount(left & right);
        }
        int agreement = n00 * n11;
        int disagreement = n01 * n10;
        int denominator = agreement + disagreement;
        return n00 + n01 + n10 + n11 < MIN_JOINT_SUPPORT || denominator == 0 ? 0
                : (double) (agreement - disagreement) / denominator;
    }

    void clear() {
        Arrays.fill(seen, 0);
        Arrays.fill(correct, 0);
    }
}
