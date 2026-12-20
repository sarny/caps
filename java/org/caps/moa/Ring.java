package org.caps.moa;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.List;

/** Fixed-capacity FIFO with indexed access for sampling without copying. */
final class Ring<T extends Serializable> implements Serializable {
    private static final long serialVersionUID = 1L;
    private final Serializable[] elements;
    private int start;
    private int size;

    Ring(int capacity) {
        elements = new Serializable[capacity];
    }

    T add(T value) {
        T evicted = size == elements.length ? get(0) : null;
        elements[(start + size) % elements.length] = value;
        if (size == elements.length) {
            start = (start + 1) % elements.length;
        } else {
            size++;
        }
        return evicted;
    }

    @SuppressWarnings("unchecked")
    T get(int index) {
        if (index < 0 || index >= size) {
            throw new IndexOutOfBoundsException(index);
        }
        return (T) elements[(start + index) % elements.length];
    }

    int size() {
        return size;
    }

    List<T> snapshot(int end) {
        List<T> result = new ArrayList<>(end);
        for (int i = 0; i < end; i++) {
            result.add(get(i));
        }
        return result;
    }
}
