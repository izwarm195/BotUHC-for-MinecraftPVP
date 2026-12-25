package pl.pvp.recorder;

import com.google.gson.JsonArray;

import java.util.Queue;
import java.util.concurrent.ConcurrentLinkedQueue;

/**
 * Event-level mouse input capture (press / release with microsecond timestamps).
 * Tick-level {@code atk_click} sampling is 20 Hz and cannot see two clicks that land inside
 * the same 50 ms tick; this records the raw GLFW mouse-button callbacks instead.
 */
public final class ClickRecorder {
    private static final Queue<Event> QUEUE = new ConcurrentLinkedQueue<>();
    private static volatile long startNanos;
    private static volatile boolean active;

    private ClickRecorder() {
    }

    public static void start() {
        QUEUE.clear();
        startNanos = System.nanoTime();
        active = true;
    }

    public static void stop() {
        active = false;
        QUEUE.clear();
    }

    /** Called from the GLFW mouse-button callback (render thread). */
    public static void onMouseButton(int button, int action) {
        if (!active) {
            return;
        }
        QUEUE.add(new Event(System.nanoTime(), button, action));
    }

    /**
     * Drains events seen since the previous tick as [[t_us, button, action], ...],
     * where t_us is microseconds since recording start and action is 1 (press) / 0 (release).
     */
    public static JsonArray drainJson() {
        JsonArray arr = new JsonArray();
        long base = startNanos;
        Event e;
        while ((e = QUEUE.poll()) != null) {
            JsonArray a = new JsonArray();
            a.add((e.nanoTime - base) / 1000L);
            a.add(e.button);
            a.add(e.action);
            arr.add(a);
        }
        return arr;
    }

    private static final class Event {
        final long nanoTime;
        final int button;
        final int action;

        Event(long nanoTime, int button, int action) {
            this.nanoTime = nanoTime;
            this.button = button;
            this.action = action;
        }
    }
}
