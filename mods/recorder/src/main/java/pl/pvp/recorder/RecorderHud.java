package pl.pvp.recorder;

import net.fabricmc.fabric.api.client.rendering.v1.hud.HudElement;
import net.minecraft.client.MinecraftClient;
import net.minecraft.client.gui.DrawContext;
import net.minecraft.client.render.RenderTickCounter;

/** Small top-left overlay: recording state, elapsed time, ticks, size, and last stop message. */
public final class RecorderHud {
    private RecorderHud() {
    }

    public static void render(DrawContext ctx, RenderTickCounter tickCounter) {
        MinecraftClient mc = MinecraftClient.getInstance();
        if (mc == null || mc.player == null || mc.options == null || mc.options.hudHidden) {
            return;
        }
        if (!RecorderConfig.showHud) {
            return;
        }
        int x = 6, y = 6;
        String line;
        int color;
        if (RecorderManager.isRecording()) {
            line = RecorderManager.hudText();
            color = 0xFFFF5555;
        } else if (LeverSwitch.exists(mc)) {
            boolean on = LeverSwitch.isOn(mc);
            line = on ? "PVP REC: OFF  (lever ON: waiting for duel)"
                    : "PVP REC: OFF  (lever OFF - flip the lever to record duels)";
            color = on ? 0xFF88FF88 : 0xFFCCCCCC;
        } else {
            line = "PVP REC: OFF  (Backspace: start/stop)";
            color = 0xFFCCCCCC;
        }
        int w = mc.textRenderer.getWidth(line);
        ctx.fill(x - 3, y - 3, x + w + 3, y + 11, 0x88000000);
        ctx.drawText(mc.textRenderer, line, x, y, color, true);
        int nextY = y + 13;
        String botLine = AutoBattle.hudText();
        if (botLine != null) {
            ctx.drawText(mc.textRenderer, botLine, x, nextY, 0xFFFFAA00, true);
            nextY += 13;
        }
        String msg = RecorderManager.lastStopMessage();
        if (msg != null && System.currentTimeMillis() - RecorderManager.lastStopMs() < 5000) {
            String m = "saved " + msg;
            if (m.length() > 110) {
                m = m.substring(0, 110) + "...";
            }
            ctx.drawText(mc.textRenderer, m, x, nextY, 0xFFAAAAAA, true);
        }
    }
}
