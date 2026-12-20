package org.caps.moa;

import java.io.Serializable;
import java.util.Arrays;

/** Detect local degradation using labelled examples relevant to the monitored class. */
final class MinorityF1Drift implements Serializable {
    private static final long serialVersionUID = 1L;
    private static final int HALF = 32;
    private static final int MIN_ACTUAL = 12;
    private static final double MIN_DROP = 0.15;
    private static final int COOLDOWN = 1200;

    private record Event(boolean actual, boolean predicted) implements Serializable {}

    private final Ring<Event>[] events;
    private final long[] lastAlarm;

    @SuppressWarnings("unchecked")
    MinorityF1Drift(int classes) {
        events = (Ring<Event>[]) new Ring<?>[classes];
        lastAlarm = new long[classes];
        Arrays.fill(lastAlarm, -COOLDOWN);
        clearEvidence();
    }

    void clearEvidence() {
        Arrays.setAll(events, i -> new Ring<>(2 * HALF));
    }

    int observe(int label, int prediction, int majority, long step) {
        events[label].add(new Event(true, label == prediction));
        if (label != prediction) {
            events[prediction].add(new Event(false, true));
        }
        double actualDrop = label == majority ? 0 : drop(label, step);
        double predictedDrop = prediction == label || prediction == majority ? 0 : drop(prediction, step);
        if (Math.max(actualDrop, predictedDrop) < MIN_DROP) {
            return -1;
        }
        return actualDrop >= predictedDrop ? label : prediction;
    }

    private double drop(int c, long step) {
        if (events[c].size() != 2 * HALF || step - lastAlarm[c] < COOLDOWN) {
            return 0;
        }
        double decrease = f1(c, 0) - f1(c, HALF);
        return Double.isFinite(decrease) ? decrease : 0;
    }

    private double f1(int c, int start) {
        int actual = 0;
        int predicted = 0;
        int truePositive = 0;
        for (int i = start; i < start + HALF; i++) {
            Event e = events[c].get(i);
            actual += e.actual() ? 1 : 0;
            predicted += e.predicted() ? 1 : 0;
            truePositive += e.actual() && e.predicted() ? 1 : 0;
        }
        return actual < MIN_ACTUAL ? Double.NaN : 2.0 * truePositive / (actual + predicted);
    }

    void recovered(int label, long step) {
        lastAlarm[label] = step;
        events[label] = new Ring<>(2 * HALF);
    }
}
