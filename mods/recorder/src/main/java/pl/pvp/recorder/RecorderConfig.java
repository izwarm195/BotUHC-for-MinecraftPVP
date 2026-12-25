package pl.pvp.recorder;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import net.fabricmc.loader.api.FabricLoader;

import java.io.IOException;
import java.io.Reader;
import java.io.Writer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

/** JSON-backed settings at config/pvprecorder.json. */
public final class RecorderConfig {
    private static final Gson GSON = new GsonBuilder().setPrettyPrinting().create();
    private static final Path PATH = FabricLoader.getInstance().getConfigDir().resolve("pvprecorder.json");

    public static boolean autoRecordMatches = true;
    public static boolean manualToggle = true;
    public static boolean showHud = true;
    public static boolean includeNearbyPlayers = true;
    public static boolean recordChat = true;
    public static boolean recordInventory = true;
    public static boolean recordWorld = true;
    public static int maxRecordSeconds = 900;
    public static String recordDir = "pvprecorder/records";
    public static boolean autoBattleMatches = false;
    public static String autoBattleAccounts = "izwarm_bot";
    public static String autoBattleHost = "127.0.0.1";
    public static int autoBattlePort = 25598;
    public static String ffaHitTriggers = "izwarm";
    /** Singleplayer test-map lever switch: when the lever at leverSwitchPos is ON, duels with the bot are recorded. */
    public static boolean leverSwitch = true;
    public static String leverSwitchPos = "-397,-61,246";

    private RecorderConfig() {
    }

    public static void load() {
        if (!Files.exists(PATH)) {
            save();
            return;
        }
        try (Reader r = Files.newBufferedReader(PATH, StandardCharsets.UTF_8)) {
            Data d = GSON.fromJson(r, Data.class);
            if (d != null) {
                autoRecordMatches = d.autoRecordMatches;
                manualToggle = d.manualToggle;
                showHud = d.showHud;
                includeNearbyPlayers = d.includeNearbyPlayers;
                recordChat = d.recordChat;
                recordInventory = d.recordInventory;
                recordWorld = d.recordWorld;
                maxRecordSeconds = Math.max(10, Math.min(7200, d.maxRecordSeconds));
                recordDir = (d.recordDir == null || d.recordDir.isBlank()) ? "pvprecorder/records" : d.recordDir;
                autoBattleMatches = d.autoBattleMatches;
                autoBattleAccounts = (d.autoBattleAccounts == null || d.autoBattleAccounts.isBlank())
                        ? "izwarm_bot" : d.autoBattleAccounts;
                autoBattleHost = (d.autoBattleHost == null || d.autoBattleHost.isBlank())
                        ? "127.0.0.1" : d.autoBattleHost.trim();
                autoBattlePort = d.autoBattlePort >= 1 && d.autoBattlePort <= 65535 ? d.autoBattlePort : 25598;
                ffaHitTriggers = (d.ffaHitTriggers == null || d.ffaHitTriggers.isBlank())
                        ? "izwarm" : d.ffaHitTriggers.trim();
                leverSwitch = d.leverSwitch;
                leverSwitchPos = d.leverSwitchPos == null ? "" : d.leverSwitchPos.trim();
            }
        } catch (IOException | RuntimeException e) {
            PvpRecorderClient.LOG.warn("[pvprecorder] could not read config, using defaults", e);
        }
    }

    public static void save() {
        Data d = new Data();
        d.autoRecordMatches = autoRecordMatches;
        d.manualToggle = manualToggle;
        d.showHud = showHud;
        d.includeNearbyPlayers = includeNearbyPlayers;
        d.recordChat = recordChat;
        d.recordInventory = recordInventory;
        d.recordWorld = recordWorld;
        d.maxRecordSeconds = maxRecordSeconds;
        d.recordDir = recordDir;
        d.autoBattleMatches = autoBattleMatches;
        d.autoBattleAccounts = autoBattleAccounts;
        d.autoBattleHost = autoBattleHost;
        d.autoBattlePort = autoBattlePort;
        d.ffaHitTriggers = ffaHitTriggers;
        d.leverSwitch = leverSwitch;
        d.leverSwitchPos = leverSwitchPos;
        try {
            Files.createDirectories(PATH.getParent());
            try (Writer w = Files.newBufferedWriter(PATH, StandardCharsets.UTF_8)) {
                GSON.toJson(d, w);
            }
        } catch (IOException e) {
            PvpRecorderClient.LOG.warn("[pvprecorder] could not write config", e);
        }
    }

    private static final class Data {
        boolean autoRecordMatches = true;
        boolean manualToggle = true;
        boolean showHud = true;
        boolean includeNearbyPlayers = true;
        boolean recordChat = true;
        boolean recordInventory = true;
        boolean recordWorld = true;
        int maxRecordSeconds = 900;
        String recordDir = "pvprecorder/records";
        boolean autoBattleMatches = false;
        String autoBattleAccounts = "izwarm_bot";
        String autoBattleHost = "127.0.0.1";
        int autoBattlePort = 25598;
        String ffaHitTriggers = "izwarm";
        boolean leverSwitch = true;
        String leverSwitchPos = "-397,-61,246";
    }
}
