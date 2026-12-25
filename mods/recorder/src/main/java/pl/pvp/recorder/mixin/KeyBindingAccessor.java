package pl.pvp.recorder.mixin;

import net.minecraft.client.option.KeyBinding;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

/** Lets the auto-battle controller emit a real key-press edge (timesPressed) for synthetic clicks. */
@Mixin(KeyBinding.class)
public interface KeyBindingAccessor {
    @Accessor("timesPressed")
    int pvprecorder$getTimesPressed();

    @Accessor("timesPressed")
    void pvprecorder$setTimesPressed(int value);
}
