package pl.pvp.recorder.mixin;

import net.minecraft.client.MinecraftClient;
import net.minecraft.client.Mouse;
import net.minecraft.client.input.MouseInput;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import pl.pvp.recorder.AutoBattle;
import pl.pvp.recorder.ClickRecorder;

/** Captures raw mouse button press/release events at sub-tick precision while a session is active. */
@Mixin(Mouse.class)
public class MouseMixin {
    @Inject(method = "onMouseButton", at = @At("HEAD"))
    private void pvprecorder$captureMouseButton(long window, MouseInput input, int action, CallbackInfo ci) {
        ClickRecorder.onMouseButton(input.button(), action);
        if (input.button() == 2 && action == 1) {
            // GLFW button 2 = middle mouse, action 1 = press. Bot accounts only.
            AutoBattle.onMiddleClick(MinecraftClient.getInstance());
        }
    }
}
