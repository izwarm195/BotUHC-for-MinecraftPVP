package pl.pvp.recorder.mixin;

import net.minecraft.client.MinecraftClient;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import pl.pvp.recorder.AutoBattle;
import pl.pvp.recorder.PvpRecorderClient;

/** Cancels vanilla pick-block when the recording toggle or the FFA middle-click used it. */
@Mixin(MinecraftClient.class)
public class MinecraftClientMixin {
    @Inject(method = "doItemPick", at = @At("HEAD"), cancellable = true)
    private void pvprecorder$suppressPickBlock(CallbackInfo ci) {
        if (PvpRecorderClient.shouldSuppressPickBlock() || AutoBattle.consumeSuppressPickBlock()) {
            ci.cancel();
        }
    }
}
