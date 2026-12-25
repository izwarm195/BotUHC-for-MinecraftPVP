package org.pvpbot;

import net.fabricmc.api.ModInitializer;
import net.fabricmc.fabric.api.command.v2.CommandRegistrationCallback;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerLifecycleEvents;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerTickEvents;
import org.pvpbot.bot.BotRegistry;
import org.pvpbot.bot.BotTicker;
import org.pvpbot.bot.NeuralBridge;
import org.pvpbot.command.PvpBotCommand;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * PVP Bot (1.21.11): a Carpet fake-player bot whose inputs come from a Python policy over a local
 * TCP connection ({@link NeuralBridge}). Spawning, skin sync and the shield/crit fixes are the only
 * other responsibilities; there is no rule-based AI in this mod.
 */
public final class PvpBotMod implements ModInitializer {
    public static final String MOD_ID = "pvp_bot";
    public static final Logger LOGGER = LoggerFactory.getLogger(MOD_ID);

    @Override
    public void onInitialize() {
        CommandRegistrationCallback.EVENT.register((dispatcher, registryAccess, environment) ->
                PvpBotCommand.register(dispatcher));

        ServerTickEvents.START_SERVER_TICK.register(NeuralBridge::onStartTick);
        ServerTickEvents.END_SERVER_TICK.register(BotTicker::onEndTick);

        ServerLifecycleEvents.SERVER_STOPPING.register(server -> {
            NeuralBridge.clear();
            BotRegistry.clear();
        });

        LOGGER.info("PVP Bot initialized");
    }
}
