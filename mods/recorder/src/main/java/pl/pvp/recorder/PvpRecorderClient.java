package pl.pvp.recorder;

import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.keybinding.v1.KeyBindingHelper;
import net.fabricmc.fabric.api.client.message.v1.ClientReceiveMessageEvents;
import net.fabricmc.fabric.api.client.networking.v1.ClientPlayConnectionEvents;
import net.fabricmc.fabric.api.client.rendering.v1.hud.HudElementRegistry;
import net.fabricmc.fabric.api.client.rendering.v1.hud.VanillaHudElements;
import net.minecraft.client.MinecraftClient;
import net.minecraft.client.option.KeyBinding;
import net.minecraft.client.util.InputUtil;
import net.minecraft.util.Identifier;
import org.lwjgl.glfw.GLFW;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Client-side PvP match recorder for 1.21.11.
 * - auto-detects mcbi.top, cntier.club, cnpvp.top (CNPVP) and gordonhim.com duels from chat and records them;
 * - Backspace starts/stops recording manually;
 * - writes per-tick JSONL.gz under <gameDir>/pvprecorder/records/.
 * Recording itself only reads local client state. For accounts listed in autoBattleAccounts the mod can
 * additionally drive the local player through the Python sequence policy; such matches are never recorded.
 */
public class PvpRecorderClient implements ClientModInitializer {
    public static final String MOD_ID = "pvprecorder";
    public static final Logger LOG = LoggerFactory.getLogger(MOD_ID);
    private static KeyBinding toggleKey;

    @Override
    public void onInitializeClient() {
        RecorderConfig.load();
        LOG.info("[pvprecorder] initializing on 1.21.11 (auto={}, manual={}, key=Backspace, clicks=mouse-events, autoBattle={}, accounts={})",
                RecorderConfig.autoRecordMatches, RecorderConfig.manualToggle, RecorderConfig.autoBattleMatches,
                RecorderConfig.autoBattleAccounts);
        try {
            KeyBinding.Category category = KeyBinding.Category.create(Identifier.of(MOD_ID, "main"));
            // New translation key so the stale "mouse.middle" saved in options.txt from older versions is ignored.
            toggleKey = KeyBindingHelper.registerKeyBinding(new KeyBinding(
                    "key.pvprecorder.record_toggle", InputUtil.Type.KEYSYM, GLFW.GLFW_KEY_BACKSPACE, category));
        } catch (Throwable t) {
            LOG.error("[pvprecorder] keybind registration failed", t);
        }

        RecorderManager.init();

        ClientReceiveMessageEvents.GAME.register((message, overlay) -> {
            if (!overlay) {
                try {
                    RecorderManager.onGameMessage(message);
                } catch (Throwable t) {
                    LOG.error("[pvprecorder] game message handler failed", t);
                }
            }
        });
        ClientReceiveMessageEvents.CHAT.register((message, signedMessage, sender, params, receptionTimestamp) -> {
            try {
                RecorderManager.onGameMessage(message.getString());
            } catch (Throwable t) {
                LOG.error("[pvprecorder] chat message handler failed", t);
            }
        });

        ClientTickEvents.START_CLIENT_TICK.register(AutoBattle::onStartTick);
        ClientTickEvents.END_CLIENT_TICK.register(client -> {
            boolean toggle = false;
            if (toggleKey != null) {
                while (toggleKey.wasPressed()) {
                    toggle = true;
                }
            }
            MatchDetector.pollCntierPending(username());
            RecorderManager.onEndTick(client, toggle);
            AutoBattle.onEndTick(client);
        });

        ClientPlayConnectionEvents.DISCONNECT.register((handler, client) -> {
            AutoBattle.stopControl("disconnect");
            RecorderManager.stop("disconnect");
            MatchDetector.reset();
        });

        try {
            HudElementRegistry.attachElementAfter(VanillaHudElements.CHAT, Identifier.of(MOD_ID, "hud"),
                    RecorderHud::render);
        } catch (Throwable t) {
            LOG.error("[pvprecorder] HUD registration failed", t);
        }
    }

    public static String username() {
        MinecraftClient mc = MinecraftClient.getInstance();
        return mc != null && mc.getSession() != null ? mc.getSession().getUsername() : "player";
    }

    /** When the toggle key is bound to the same key as vanilla pick-block, cancel pick-block. */
    public static boolean shouldSuppressPickBlock() {
        MinecraftClient mc = MinecraftClient.getInstance();
        if (mc == null || mc.options == null || toggleKey == null) {
            return false;
        }
        try {
            return KeyBindingHelper.getBoundKeyOf(toggleKey).equals(KeyBindingHelper.getBoundKeyOf(mc.options.pickItemKey));
        } catch (Throwable t) {
            return false;
        }
    }
}
