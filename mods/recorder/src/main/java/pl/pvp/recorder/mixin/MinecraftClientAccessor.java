package pl.pvp.recorder.mixin;

import net.minecraft.client.MinecraftClient;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;
import org.spongepowered.asm.mixin.gen.Invoker;

/**
 * Lets auto-battle run attack/use while the ESC menu is open. The vanilla input handler
 * (handleInputEvents) is skipped whenever a screen is open, so the controller calls these
 * private MinecraftClient helpers directly instead.
 */
@Mixin(MinecraftClient.class)
public interface MinecraftClientAccessor {
    @Invoker("doAttack")
    boolean pvprecorder$doAttack();

    @Invoker("doItemUse")
    void pvprecorder$doItemUse();

    @Accessor("attackCooldown")
    int pvprecorder$getAttackCooldown();

    @Accessor("attackCooldown")
    void pvprecorder$setAttackCooldown(int value);

    @Accessor("itemUseCooldown")
    int pvprecorder$getItemUseCooldown();
}
