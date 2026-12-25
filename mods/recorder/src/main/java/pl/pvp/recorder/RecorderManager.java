package pl.pvp.recorder;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonObject;
import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.client.MinecraftClient;
import net.minecraft.entity.effect.StatusEffect;
import net.minecraft.item.Item;
import net.minecraft.registry.Registries;
import net.minecraft.text.Text;
import net.minecraft.util.Identifier;

import java.io.Writer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.Instant;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ConcurrentLinkedQueue;

/** Owns the active recording session, tick sampling, chat queue and status file. */
public final class RecorderManager {
    private static final Gson GSON = new GsonBuilder().create();
    private static final Gson PRETTY = new GsonBuilder().setPrettyPrinting().create();
    private static final ConcurrentLinkedQueue<String> CHAT_QUEUE = new ConcurrentLinkedQueue<>();
    private static final Object CHAT_LOG_LOCK = new Object();
    private static final TickSampler.State STATE = new TickSampler.State();
    private static RecorderSession session;
    private static int tickIndex = 0;
    private static int pendingStopTicks = -1;
    private static String lastStopMessage;
    private static long lastStopMs = 0;
    private static boolean suppressAutoUntilNextMatch = false;
    private static int lastAutoSkipEpoch = -1;
    private static boolean leverOn = false;
    private static boolean leverKnown = false;
    private static int leverSkipEpoch = -1;

    private RecorderManager() {
    }

    public static void init() {
        try {
            Path dir = FabricLoader.getInstance().getGameDir().resolve("pvprecorder");
            Files.createDirectories(dir);
            dumpRegistries(dir.resolve("registries.json"));
            writeStatus();
        } catch (Throwable t) {
            PvpRecorderClient.LOG.warn("[pvprecorder] init files failed", t);
        }
    }

    public static boolean isRecording() {
        return session != null;
    }

    public static String hudText() {
        RecorderSession s = session;
        if (s == null) {
            return "";
        }
        long sec = (System.currentTimeMillis() - s.startedAtMs) / 1000;
        MatchDetector.MatchInfo m = MatchDetector.currentInfo();
        String mode = m != null && m.mode != null ? m.mode : "manual";
        String opp = m != null && m.opponent != null ? " vs " + m.opponent : "";
        return String.format("%s REC [%s]%s  %ds  %dt  %.1fKB", s.isAuto() ? "AUTO" : "MAN", mode, opp, sec,
                s.ticks(), s.bytes() / 1024.0);
    }

    public static String lastStopMessage() {
        return lastStopMessage;
    }

    public static long lastStopMs() {
        return lastStopMs;
    }

    // ---- chat / match events (may arrive off the render thread) ----
    public static void onGameMessage(String raw) {
        onGameMessage(raw, null);
    }

    public static void onGameMessage(Text message) {
        if (message != null) {
            onGameMessage(message.getString(), message);
        }
    }

    private static void onGameMessage(String raw, Text source) {
        try {
            String server = currentServerAddress();
            MatchDetector.setServer(server);
            String s = MatchDetector.clean(raw);
            if (s.isEmpty()) {
                return;
            }
            // Log before parsing so a parser failure still leaves the raw chat behind.
            String lower = server.toLowerCase(Locale.ROOT);
            if (lower.contains("cntier")) {
                appendServerChatLog("cntier-chat.log", s);
            } else if (lower.contains("cnpvp")) {
                appendServerChatLog("cnpvp-chat.log", s);
            } else if (lower.contains("gordonhim")) {
                appendServerChatLog("gordonhim-chat.log", s);
                if (source != null) {
                    // Only bot accounts react to invites; the recorder account keeps the vanilla prompt.
                    AutoBattle.onGordonHimMessage(source, s);
                }
            }
            String self = PvpRecorderClient.username();
            MatchDetector.onChat(raw, self);
            if (session != null && RecorderConfig.recordChat) {
                if (s.length() > 200) {
                    s = s.substring(0, 200);
                }
                CHAT_QUEUE.add(s);
                while (CHAT_QUEUE.size() > 64) {
                    CHAT_QUEUE.poll();
                }
            }
        } catch (Throwable t) {
            // A bug in chat handling must never disconnect the client.
            PvpRecorderClient.LOG.error("[pvprecorder] chat handling failed (ignored)", t);
        }
    }

    private static String currentServerAddress() {
        try {
            MinecraftClient mc = MinecraftClient.getInstance();
            if (mc != null) {
                if (mc.getCurrentServerEntry() != null) {
                    return mc.getCurrentServerEntry().address;
                }
                if (mc.isInSingleplayer()) {
                    return "singleplayer";
                }
            }
        } catch (Throwable ignored) {
        }
        return "unknown";
    }

    /** Debug log of every chat line for a supported server, used to keep the parsers in sync. */
    private static void appendServerChatLog(String fileName, String s) {
        try {
            synchronized (CHAT_LOG_LOCK) {
                Path dir = FabricLoader.getInstance().getGameDir().resolve("pvprecorder");
                Files.createDirectories(dir);
                String line = Instant.now() + " " + s.replace("\r", "\\r").replace("\n", "\\n")
                        + System.lineSeparator();
                Files.writeString(dir.resolve(fileName), line, StandardCharsets.UTF_8,
                        StandardOpenOption.CREATE, StandardOpenOption.APPEND);
            }
        } catch (Throwable ignored) {
        }
    }

    public static synchronized void onMatchStart(MatchDetector.MatchInfo info) {
        PvpRecorderClient.LOG.info("[pvprecorder] match start detected: {}", info.summary());
        if (AutoBattle.onMatchStart(info)) {
            // Bot account: auto-battle owns this match; never record it.
            if (session != null) {
                stop("auto_battle");
            }
            suppressAutoUntilNextMatch = false;
            return;
        }
        suppressAutoUntilNextMatch = false;
        boolean wasManual = false;
        if (session != null && !session.matches(info)) {
            // A new match/round began before the previous recording shut down: close the old file so every
            // stored recording holds exactly one match (and its tick counter restarts at 0 in the new file).
            wasManual = !session.isAuto();
            stop("new_match");
        }
        if (info.mode == null) {
            // Servers that do not announce the kit in chat only reveal it in the inventory.
            tryResolveMode(MinecraftClient.getInstance());
        }
        maybeStartAuto(info);
        if (wasManual && session == null) {
            start("manual", info);
        }
    }

    /** Only sword, shield axe and build UHC are auto-recorded; manuals still work for any mode. */
    private static boolean isAutoModeAllowed(String mode) {
        return "sword".equals(mode) || "shield_axe".equals(mode) || "buhc".equals(mode);
    }

    private static synchronized void maybeStartAuto(MatchDetector.MatchInfo info) {
        if (AutoBattle.ownsMatch(info)) {
            return;
        }
        if (!RecorderConfig.autoRecordMatches || session != null || suppressAutoUntilNextMatch) {
            return;
        }
        if (MatchDetector.isSingleplayerArena(info) && !leverOn) {
            // Singleplayer test arena: the floor lever switch is the recording switch.
            if (info.epoch != leverSkipEpoch) {
                leverSkipEpoch = info.epoch;
                PvpRecorderClient.LOG.info("[pvprecorder] auto recording skipped: singleplayer lever switch is OFF");
            }
            return;
        }
        if (info == null || !info.active || info.mode == null) {
            return;
        }
        if (!isAutoModeAllowed(info.mode)) {
            if (info.epoch != lastAutoSkipEpoch) {
                lastAutoSkipEpoch = info.epoch;
                PvpRecorderClient.LOG.info(
                        "[pvprecorder] auto recording skipped: mode={} is not sword/shield_axe/buhc", info.mode);
            }
            return;
        }
        start("auto", info);
    }

    public static synchronized void onMatchEnd(MatchDetector.MatchInfo info) {
        PvpRecorderClient.LOG.info("[pvprecorder] match end detected: {}", info.summary());
        AutoBattle.onMatchEnd(info);
        if (session != null && session.matches(info)) {
            pendingStopTicks = 20;   // keep ~1 s for winner / duration lines and final tick state
        }
    }

    public static synchronized void onMatchInfoChanged() {
        MatchDetector.MatchInfo info = MatchDetector.currentInfo();
        AutoBattle.onMatchInfoChanged(info);
        if (session != null && info != null) {
            session.writeMatchUpdate(info);
            writeStatus();
        }
        maybeStartAuto(info);
    }

    // ---- tick loop ----
    public static synchronized void onEndTick(MinecraftClient mc, boolean togglePressed) {
        if (AutoBattle.isControlling() && session != null) {
            stop("auto_battle");
        }
        if (togglePressed && AutoBattle.isControlling()) {
            // Manual recording stays off while the policy is playing.
            togglePressed = false;
        }
        if (togglePressed && RecorderConfig.manualToggle) {
            if (session != null) {
                stop("manual");
                if (MatchDetector.currentInfo() != null && MatchDetector.currentInfo().active) {
                    suppressAutoUntilNextMatch = true;
                }
            } else {
                start("manual", MatchDetector.currentInfo());
            }
        }
        if (pendingStopTicks >= 0) {
            pendingStopTicks--;
            if (pendingStopTicks <= 0) {
                pendingStopTicks = -1;
                if (session != null && session.isAuto()) {
                    stop("match_end");
                }
            }
        }
        updateLeverSwitch(mc);
        if (session == null) {
            // The kit may arrive a few ticks after the "arena entered" / "Round N starts!" line
            // (cntier gives items only after the teleport), so keep resolving the mode even when
            // no session is open yet; resolving it triggers onMatchInfoChanged -> maybeStartAuto.
            if (mc.player != null && mc.world != null) {
                tryResolveMode(mc);
            }
            CHAT_QUEUE.clear();
            return;
        }
        if (mc.player == null || mc.world == null) {
            stop("no_world");
            return;
        }
        tryResolveMode(mc);
        long elapsedMs = System.currentTimeMillis() - session.startedAtMs;
        if (elapsedMs > RecorderConfig.maxRecordSeconds * 1000L) {
            stop("max_duration");
            return;
        }
        List<String> chats = new ArrayList<>();
        String c;
        while ((c = CHAT_QUEUE.poll()) != null) {
            chats.add(c);
        }
        try {
            JsonObject tick = TickSampler.build(mc, tickIndex, STATE, chats, ClickRecorder.drainJson());
            session.writeTick(tick);
            tickIndex++;
        } catch (Throwable t) {
            PvpRecorderClient.LOG.warn("[pvprecorder] tick sampling failed", t);
        }
        if (tickIndex % 20 == 0) {
            writeStatus();
        }
    }

    /**
     * Polls the singleplayer test-map lever switch: lever ON records the running duel (and lets the next
     * duel start automatically via onMatchStart); lever OFF stops an active auto duel recording.
     */
    private static void updateLeverSwitch(MinecraftClient mc) {
        if (!LeverSwitch.isConfigured() || mc == null || mc.player == null || mc.world == null
                || !mc.isInSingleplayer()) {
            leverOn = false;
            leverKnown = false;
            return;
        }
        boolean on = LeverSwitch.isOn(mc);
        if (!leverKnown) {
            leverKnown = true;
            leverOn = on;
            PvpRecorderClient.LOG.info("[pvprecorder] lever switch at {} is {}", LeverSwitch.posString(),
                    on ? "ON" : "OFF");
        } else if (on != leverOn) {
            leverOn = on;
            PvpRecorderClient.LOG.info("[pvprecorder] lever switch -> {}", on ? "ON" : "OFF");
        }
        MatchDetector.MatchInfo info = MatchDetector.currentInfo();
        if (!on) {
            if (session != null && session.isAuto() && MatchDetector.isSingleplayerArena(info) && session.matches(info)) {
                stop("lever_off");
            }
            return;
        }
        // Lever ON: start recording a duel that is already running (e.g. switched on mid-duel).
        if (session == null && info != null && info.active && info.mode != null
                && MatchDetector.isSingleplayerArena(info) && !suppressAutoUntilNextMatch
                && RecorderConfig.autoRecordMatches && isAutoModeAllowed(info.mode) && !AutoBattle.ownsMatch(info)) {
            start("auto", info);
        }
    }

    private static void tryResolveMode(MinecraftClient mc) {
        try {
            MatchDetector.MatchInfo info = MatchDetector.currentInfo();
            if (info == null || !info.active || info.mode != null) {
                return;
            }
            KitClassifier.Detected detected = KitClassifier.detect(mc.player);
            if (detected != null && MatchDetector.applyMode(detected.mode(), detected.kit())) {
                onMatchInfoChanged();
            }
        } catch (Throwable ignored) {
        }
    }

    // ---- session lifecycle ----
    public static synchronized void start(String source, MatchDetector.MatchInfo info) {
        if (session != null) {
            return;
        }
        if (AutoBattle.isControlling()) {
            PvpRecorderClient.LOG.info("[pvprecorder] recording skipped: auto-battle is in control");
            return;
        }
        MinecraftClient mc = MinecraftClient.getInstance();
        String self = PvpRecorderClient.username();
        String server = "unknown";
        try {
            if (mc.getCurrentServerEntry() != null) {
                server = mc.getCurrentServerEntry().address;
            } else if (mc.isInSingleplayer()) {
                server = "singleplayer";
            }
        } catch (Throwable ignored) {
        }
        try {
            if (info != null && info.mode == null && mc.player != null) {
                KitClassifier.Detected detected = KitClassifier.detect(mc.player);
                if (detected != null) {
                    MatchDetector.applyMode(detected.mode(), detected.kit());
                }
            }
        } catch (Throwable ignored) {
        }
        Path dir = FabricLoader.getInstance().getGameDir().resolve(RecorderConfig.recordDir);
        if (info != null && (MatchDetector.isSingleplayerArena(info) || "Bot1".equalsIgnoreCase(info.opponent))) {
            // keep test-arena / Bot1 recordings out of the human-match training pool
            dir = dir.resolveSibling(dir.getFileName().toString() + "_bot1");
        }
        JsonObject extra = new JsonObject();
        extra.addProperty("auto_record_matches", RecorderConfig.autoRecordMatches);
        extra.addProperty("include_nearby_players", RecorderConfig.includeNearbyPlayers);
        extra.addProperty("record_inventory", RecorderConfig.recordInventory);
        extra.addProperty("record_world", RecorderConfig.recordWorld);
        extra.addProperty("record_chat", RecorderConfig.recordChat);
        try {
            session = new RecorderSession(dir, source, info, self, server, extra);
            tickIndex = 0;
            pendingStopTicks = -1;
            STATE.reset();
            CHAT_QUEUE.clear();
            ClickRecorder.start();
            lastStopMessage = null;
            PvpRecorderClient.LOG.info("[pvprecorder] REC START ({}) -> {}", source, session.file);
            writeStatus();
        } catch (Throwable t) {
            session = null;
            PvpRecorderClient.LOG.error("[pvprecorder] could not start recording", t);
        }
    }

    public static synchronized void stop(String reason) {
        if (session == null) {
            return;
        }
        RecorderSession s = session;
        session = null;
        pendingStopTicks = -1;
        ClickRecorder.stop();
        lastStopMessage = s.stop(reason);
        lastStopMs = System.currentTimeMillis();
        writeStatus();
    }

    private static void writeStatus() {
        try {
            Path dir = FabricLoader.getInstance().getGameDir().resolve("pvprecorder");
            Files.createDirectories(dir);
            JsonObject o = new JsonObject();
            RecorderSession s = session;
            o.addProperty("recording", s != null);
            if (s != null) {
                o.addProperty("source", s.source);
                o.addProperty("file", s.file.toString());
                o.addProperty("started_at_ms", s.startedAtMs);
                o.addProperty("ticks", s.ticks());
                o.addProperty("bytes", s.bytes());
                MatchDetector.MatchInfo m = MatchDetector.currentInfo();
                if (m != null) {
                    if (m.mode != null) o.addProperty("mode", m.mode);
                    if (m.opponent != null) o.addProperty("opponent", m.opponent);
                    if (m.kit != null) o.addProperty("kit", m.kit);
                    if (m.arena != null) o.addProperty("arena", m.arena);
                }
            } else {
                o.addProperty("last_stop_message", lastStopMessage == null ? "" : lastStopMessage);
                o.addProperty("last_stop_ms", lastStopMs);
            }
            o.addProperty("updated_at_ms", System.currentTimeMillis());
            try (Writer w = Files.newBufferedWriter(dir.resolve("status.json"), StandardCharsets.UTF_8)) {
                GSON.toJson(o, w);
            }
        } catch (Throwable ignored) {
        }
    }

    private static void dumpRegistries(Path path) {
        try {
            JsonObject root = new JsonObject();
            JsonObject items = new JsonObject();
            for (Item item : Registries.ITEM) {
                int raw = Registries.ITEM.getRawId(item);
                Identifier id = Registries.ITEM.getId(item);
                items.addProperty(Integer.toString(raw), id.toString());
            }
            JsonObject effects = new JsonObject();
            for (StatusEffect eff : Registries.STATUS_EFFECT) {
                int raw = Registries.STATUS_EFFECT.getRawId(eff);
                Identifier id = Registries.STATUS_EFFECT.getId(eff);
                effects.addProperty(Integer.toString(raw), id.toString());
            }
            root.add("items", items);
            root.add("effects", effects);
            try (Writer w = Files.newBufferedWriter(path, StandardCharsets.UTF_8)) {
                PRETTY.toJson(root, w);
            }
        } catch (Throwable t) {
            PvpRecorderClient.LOG.warn("[pvprecorder] registry dump failed", t);
        }
    }
}
