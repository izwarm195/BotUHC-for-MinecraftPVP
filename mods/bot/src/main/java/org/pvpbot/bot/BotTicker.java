package org.pvpbot.bot;

import net.minecraft.server.MinecraftServer;
import net.minecraft.server.network.ServerPlayerEntity;

/**
 * End-of-tick maintenance: dead-bot cleanup, skin sync, then the neural bridge observation.
 * The neural observation runs last so it sees the state after all bot bookkeeping for this tick.
 */
public final class BotTicker {
    private static final int CLEANUP_INTERVAL = 10;
    private static int tickCounter = 0;

    private BotTicker() {
    }

    public static void onEndTick(MinecraftServer server) {
        tickCounter++;
        if (tickCounter % CLEANUP_INTERVAL == 0) {
            BotRegistry.cleanupDeadBots(server);
        }
        for (String name : BotRegistry.getAllBots()) {
            ServerPlayerEntity bot = BotRegistry.getBot(server, name);
            if (bot != null && bot.isAlive()) {
                BotSkin.sync(server, bot);
            }
        }
        NeuralBridge.onEndTick(server);
    }
}
