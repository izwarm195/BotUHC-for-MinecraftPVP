package pl.pvp.recorder;

import com.google.gson.Gson;
import com.google.gson.JsonObject;

import java.io.BufferedOutputStream;
import java.io.BufferedWriter;
import java.io.FilterOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.io.OutputStreamWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.time.LocalDateTime;
import java.time.ZoneId;
import java.time.format.DateTimeFormatter;
import java.util.zip.GZIPOutputStream;

/** One gzipped JSONL file per recording: meta line, tick lines, meta_update / end lines. */
public final class RecorderSession {
    private static final Gson GSON = new Gson();
    private static final DateTimeFormatter FMT = DateTimeFormatter.ofPattern("yyyyMMdd-HHmmss");

    public final Path file;
    public final long startedAtMs;
    public final String source;       // "auto" or "manual"
    private final MatchDetector.MatchInfo match;
    private final CountingOutputStream counter;
    private final GZIPOutputStream gz;
    private final BufferedWriter writer;
    private int ticks = 0;
    private long lastFlushMs = 0;
    private boolean closed = false;

    public RecorderSession(Path dir, String source, MatchDetector.MatchInfo match, String self, String server,
                           JsonObject extraMeta) throws IOException {
        this.startedAtMs = System.currentTimeMillis();
        this.source = source;
        this.match = match;
        Files.createDirectories(dir);
        String mode = match != null && match.mode != null ? match.mode
                : ("auto".equals(source) ? "unknown" : "manual");
        String opp = match != null && match.opponent != null ? match.opponent : "unknown";
        String base = LocalDateTime.ofInstant(Instant.ofEpochMilli(startedAtMs), ZoneId.systemDefault()).format(FMT)
                + "_" + source + "_" + sanitize(mode) + "_vs_" + sanitize(opp);
        Path outFile = dir.resolve(base + ".jsonl.gz");
        for (int n = 2; Files.exists(outFile); n++) {
            outFile = dir.resolve(base + "_" + n + ".jsonl.gz");
        }
        this.file = outFile;
        this.counter = new CountingOutputStream(Files.newOutputStream(file));
        this.gz = new GZIPOutputStream(new BufferedOutputStream(counter, 1 << 16), 1 << 15);
        this.writer = new BufferedWriter(new OutputStreamWriter(gz, StandardCharsets.UTF_8), 1 << 15);

        JsonObject meta = new JsonObject();
        meta.addProperty("type", "meta");
        meta.addProperty("format", "pvprecorder-v2");
        meta.addProperty("mod_version", "0.1.0");
        meta.addProperty("mc_version", "1.21.11");
        meta.addProperty("started_at_ms", startedAtMs);
        meta.addProperty("started_at", Instant.ofEpochMilli(startedAtMs).toString());
        meta.addProperty("self", self);
        meta.addProperty("server", server);
        meta.addProperty("source", source);
        if (match != null) {
            addMatch(meta, match);
        }
        if (extraMeta != null) {
            meta.add("config", extraMeta);
        }
        writeLine(GSON.toJson(meta));
        flush();
    }

    public boolean isAuto() {
        return "auto".equals(source);
    }

    public boolean matches(MatchDetector.MatchInfo info) {
        return match != null && info != null && match.epoch == info.epoch;
    }

    public synchronized void writeTick(JsonObject tick) {
        if (closed) {
            return;
        }
        writeLine(GSON.toJson(tick));
        ticks++;
        long now = System.currentTimeMillis();
        if (now - lastFlushMs >= 1000) {
            flush();
            lastFlushMs = now;
        }
    }

    public synchronized void writeEvent(JsonObject event) {
        if (closed) {
            return;
        }
        writeLine(GSON.toJson(event));
        flush();
    }

    public synchronized void writeMatchUpdate(MatchDetector.MatchInfo info) {
        if (closed || info == null) {
            return;
        }
        JsonObject o = new JsonObject();
        o.addProperty("type", "match_update");
        o.addProperty("ts", System.currentTimeMillis());
        addMatch(o, info);
        writeEvent(o);
    }

    private static void addMatch(JsonObject o, MatchDetector.MatchInfo m) {
        o.addProperty("match_epoch", m.epoch);
        if (m.self != null) o.addProperty("self", m.self);
        if (m.opponent != null) o.addProperty("opponent", m.opponent);
        if (m.kit != null) o.addProperty("kit", m.kit);
        if (m.mode != null) o.addProperty("mode", m.mode);
        if (m.arena != null) o.addProperty("arena", m.arena);
        if (m.winner != null) o.addProperty("winner", m.winner);
        if (m.durationText != null) o.addProperty("duration_text", m.durationText);
    }

    public synchronized long bytes() {
        return counter.count;
    }

    public synchronized int ticks() {
        return ticks;
    }

    public synchronized String stop(String reason) {
        if (closed) {
            return "already closed";
        }
        long dur = System.currentTimeMillis() - startedAtMs;
        JsonObject end = new JsonObject();
        end.addProperty("type", "end");
        end.addProperty("reason", reason);
        end.addProperty("ts", System.currentTimeMillis());
        end.addProperty("duration_ms", dur);
        end.addProperty("ticks", ticks);
        end.addProperty("bytes", counter.count);
        if (match != null) {
            addMatch(end, match);
        }
        writeLine(GSON.toJson(end));
        try {
            writer.flush();
            gz.finish();
            writer.close();
        } catch (IOException e) {
            PvpRecorderClient.LOG.warn("[pvprecorder] error closing recording", e);
        }
        closed = true;
        String msg = String.format("%s: %d ticks, %.1fs, %.1f KB -> %s", reason, ticks, dur / 1000.0,
                counter.count / 1024.0, file.getFileName());
        PvpRecorderClient.LOG.info("[pvprecorder] stopped ({})", msg);
        return msg;
    }

    private void writeLine(String line) {
        try {
            writer.write(line);
            writer.newLine();
        } catch (IOException e) {
            PvpRecorderClient.LOG.warn("[pvprecorder] write failed", e);
        }
    }

    private void flush() {
        try {
            writer.flush();
            gz.flush();
            lastFlushMs = System.currentTimeMillis();
        } catch (IOException e) {
            PvpRecorderClient.LOG.warn("[pvprecorder] flush failed", e);
        }
    }

    private static String sanitize(String s) {
        if (s == null || s.isBlank()) {
            return "unknown";
        }
        String out = s.trim().replaceAll("[^A-Za-z0-9_-]+", "_");
        return out.length() > 24 ? out.substring(0, 24) : out;
    }

    private static final class CountingOutputStream extends FilterOutputStream {
        long count = 0;

        CountingOutputStream(OutputStream out) {
            super(out);
        }

        @Override
        public void write(int b) throws IOException {
            out.write(b);
            count++;
        }

        @Override
        public void write(byte[] b, int off, int len) throws IOException {
            out.write(b, off, len);
            count += len;
        }
    }
}
