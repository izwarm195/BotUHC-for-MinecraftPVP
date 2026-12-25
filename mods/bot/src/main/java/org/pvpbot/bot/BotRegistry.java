package org.pvpbot.bot;

import net.minecraft.server.MinecraftServer;
import net.minecraft.server.command.ServerCommandSource;
import net.minecraft.server.network.ServerPlayerEntity;
import org.pvpbot.PvpBotMod;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.Map;
import java.util.Set;

/**
 * Tracks the fake players controlled by this mod. Bots are ordinary Carpet fake players created with
 * {@code /player <name> spawn ...}; the mod only keeps the name set, kills them on removal and forgets
 * them once they die or their entity disappears.
 */
public final class BotRegistry {
    private static final Set<String> BOTS = new LinkedHashSet<>();
    private static final Map<String, Integer> MISSING_CHECKS = new HashMap<>();
    private static final int MAX_MISSING_CHECKS = 5;

    private BotRegistry() {
    }

    /** Spawns a Carpet fake player at the command source's position and starts tracking it. */
    public static boolean spawn(MinecraftServer server, String name, ServerCommandSource source) {
        ServerPlayerEntity existing = server.getPlayerManager().getPlayer(name);
        if (existing != null) {
            boolean fake = BOTS.contains(name) || existing.getClass().getName().startsWith("carpet.patches.");
            if (!fake || existing.isAlive()) {
                return false; // name taken by an online player, or the bot is already alive
            }
            // A dead fake-player entity still lingering in the player list: drop it before spawning a fresh one.
            forget(name, server);
            try {
                server.getCommandManager().getDispatcher()
                        .execute("player " + name + " kill", server.getCommandSource());
            } catch (Exception ignored) {
            }
        } else if (BOTS.contains(name)) {
            // The bot died or vanished and the periodic cleanup has not dropped it yet. Forget the stale entry
            // now, otherwise `pvpbot spawn` right after a duel (kit buttons) would silently refuse to respawn it.
            forget(name, server);
        }
        var dispatcher = server.getCommandManager().getDispatcher();
        String dimension = source.getWorld().getRegistryKey().getValue().toString();
        try {
            dispatcher.execute("player " + name + " spawn at ~ ~ ~ facing 0 0 in " + dimension + " in survival", source);
        } catch (Exception e) {
            try {
                dispatcher.execute("player " + name + " spawn", source);
                dispatcher.execute("gamemode survival " + name, server.getCommandSource());
            } catch (Exception e2) {
                PvpBotMod.LOGGER.warn("Failed to spawn bot '{}': {}", name, e2.getMessage());
                return false;
            }
        }
        BOTS.add(name);
        MISSING_CHECKS.remove(name);
        PvpBotMod.LOGGER.info("Spawned bot '{}'", name);
        return true;
    }

    /** Starts tracking an already-online player (for example a fake player spawned by hand). */
    public static void adopt(String name) {
        BOTS.add(name);
        MISSING_CHECKS.remove(name);
        PvpBotMod.LOGGER.info("Adopted bot '{}'", name);
    }

    public static boolean remove(MinecraftServer server, String name, ServerCommandSource source) {
        if (!BOTS.remove(name)) {
            return false;
        }
        MISSING_CHECKS.remove(name);
        NeuralBridge.remove(name, server);
        kill(server, name, source);
        PvpBotMod.LOGGER.info("Removed bot '{}'", name);
        return true;
    }

    public static int removeAll(MinecraftServer server, ServerCommandSource source) {
        int count = BOTS.size();
        for (String name : new ArrayList<>(BOTS)) {
            NeuralBridge.remove(name, server);
            kill(server, name, source);
        }
        BOTS.clear();
        MISSING_CHECKS.clear();
        PvpBotMod.LOGGER.info("Removed {} bots", count);
        return count;
    }

    /** Forgets bots that died or whose entity has been missing for several consecutive checks. */
    public static void cleanupDeadBots(MinecraftServer server) {
        for (String name : new ArrayList<>(BOTS)) {
            ServerPlayerEntity bot = server.getPlayerManager().getPlayer(name);
            if (bot == null) {
                int missing = MISSING_CHECKS.merge(name, 1, Integer::sum);
                if (missing >= MAX_MISSING_CHECKS) {
                    forget(name, server);
                    PvpBotMod.LOGGER.info("Removed bot '{}' (entity gone)", name);
                }
                continue;
            }
            MISSING_CHECKS.remove(name);
            if (!bot.isAlive() || bot.getHealth() <= 0.0f || bot.isDead()) {
                forget(name, server);
                try {
                    server.getCommandManager().getDispatcher()
                            .execute("player " + name + " kill", server.getCommandSource());
                } catch (Exception ignored) {
                }
                PvpBotMod.LOGGER.info("Removed dead bot '{}'", name);
            }
        }
    }

    private static void forget(String name, MinecraftServer server) {
        BOTS.remove(name);
        MISSING_CHECKS.remove(name);
        NeuralBridge.remove(name, server);
    }

    private static void kill(MinecraftServer server, String name, ServerCommandSource source) {
        var dispatcher = server.getCommandManager().getDispatcher();
        try {
            dispatcher.execute("clear " + name, server.getCommandSource());
        } catch (Exception ignored) {
        }
        try {
            dispatcher.execute("player " + name + " kill", source);
        } catch (Exception ignored) {
        }
    }

    public static ServerPlayerEntity getBot(MinecraftServer server, String name) {
        return server.getPlayerManager().getPlayer(name);
    }

    public static Set<String> getAllBots() {
        return Collections.unmodifiableSet(new LinkedHashSet<>(BOTS));
    }

    public static boolean isTracked(String name) {
        return BOTS.contains(name);
    }

    public static int getBotCount() {
        return BOTS.size();
    }

    public static void clear() {
        BOTS.clear();
        MISSING_CHECKS.clear();
    }
}
